"""Ekstraksi NDVI per titik dengan penyangga 20 m di Earth Engine dan audit kualitas lokal."""

import pandas as pd

BUFFER_M = 20
SCALE_M = 10
MAX_PIXELS = 1e9
S2_COLLECTION = "COPERNICUS/S2_SR_HARMONIZED"
CLOUD_SCL_EXCLUDE = (3, 8, 9, 10, 11)


def mask_clouds_gee(img):
    """Sembunyikan piksel SCL awan, bayangan awan, salju, dan keramaian sensor."""
    import ee

    scl = img.select("SCL")
    good = scl.neq(3)
    for code in CLOUD_SCL_EXCLUDE[1:]:
        good = good.And(scl.neq(code))
    return img.updateMask(good)


def add_ndvi_gee(img):
    """Tambahkan pita NDVI dari B8 (NIR) dan B4 (merah)."""
    return img.addBands(img.normalizedDifference(["B8", "B4"]).rename("NDVI"))


def s2_ndvi_collection_gee(geom, start: str | None = None, end: str | None = None):
    """Koleksi S2 SR Harmonized bebas awan dengan pita NDVI."""
    import ee

    coll = ee.ImageCollection(S2_COLLECTION).filterBounds(geom).map(mask_clouds_gee).map(add_ndvi_gee)
    if start is not None:
        coll = coll.filterDate(start, end)
    return coll


def extract_monthly_ndvi_gee(
    features,
    start: str,
    end: str,
    buffer_m: int = BUFFER_M,
    scale_m: int = SCALE_M,
    max_pixels: float = MAX_PIXELS,
):
    """Ekstrak statistik NDVI bulanan pada buffer titik beserta jumlah observasi valid."""
    import ee

    s2c = s2_ndvi_collection_gee(None, start, end).filterBounds(features.geometry()).select("NDVI")
    composite = s2c.median()
    reducer = (
        ee.Reducer.mean()
        .combine(ee.Reducer.median(), "", True)
        .combine(ee.Reducer.min(), "", True)
        .combine(ee.Reducer.max(), "", True)
    )

    def per_feature(f):
        g = f.geometry().buffer(buffer_m)
        stats = composite.reduceRegion(reducer, g, scale_m, maxPixels=max_pixels)
        n_obs = s2c.count().reduceRegion(ee.Reducer.mean(), g, scale_m, maxPixels=max_pixels).get("NDVI")
        return f.set(
            {
                "ndvi_mean": stats.get("NDVI_mean"),
                "ndvi_median": stats.get("NDVI_median"),
                "ndvi_min": stats.get("NDVI_min"),
                "ndvi_max": stats.get("NDVI_max"),
                "n_obs_ndvi": n_obs,
                "buffer_m": buffer_m,
            }
        )

    return features.map(per_feature)


def audit_ndvi_quality(
    df: pd.DataFrame,
    column: str = "ndvi_mean",
    group_cols: list[str] | None = None,
) -> dict:
    """Ukur kelengkapan, rentang nilai, dan degenerasi satu piksel pada tabel NDVI."""
    values = pd.to_numeric(df[column], errors="coerce") if column in df.columns else pd.Series(dtype=float)
    n_rows = len(df)
    result = {
        "n_rows": n_rows,
        "column": column,
        "column_exists": column in df.columns,
        "n_missing": int(values.isna().sum()),
        "share_missing": round(float(values.isna().mean()), 6) if n_rows else 0.0,
        "n_below_zero": int((values < 0).sum()),
        "min": float(values.min()) if values.notna().any() else None,
        "max": float(values.max()) if values.notna().any() else None,
        "mean": round(float(values.mean()), 6) if values.notna().any() else None,
        "median": round(float(values.median()), 6) if values.notna().any() else None,
    }
    if group_cols and all(c in df.columns for c in group_cols):
        group = df.groupby(group_cols, dropna=False)
        if {"ndvi_mean", "ndvi_max", "ndvi_min"}.issubset(df.columns):
            stats = group.agg(
                mean=("ndvi_mean", "mean"),
                mx=("ndvi_max", "max"),
                mn=("ndvi_min", "min"),
            ).dropna()
            degenerate = (stats["mean"] == stats["mx"]) & (stats["mean"] == stats["mn"])
            result["n_groups"] = int(len(stats))
            result["n_degenerate_groups"] = int(degenerate.sum())
            result["share_degenerate_groups"] = round(float(degenerate.mean()), 6) if len(stats) else 0.0
        elif {"ndvi_mean", "ndvi_max"}.issubset(df.columns):
            stats = group.agg(mean=("ndvi_mean", "mean"), mx=("ndvi_max", "max")).dropna()
            degenerate = stats["mean"] == stats["mx"]
            result["n_groups"] = int(len(stats))
            result["n_degenerate_groups"] = int(degenerate.sum())
            result["share_degenerate_groups"] = round(float(degenerate.mean()), 6) if len(stats) else 0.0
    return result
