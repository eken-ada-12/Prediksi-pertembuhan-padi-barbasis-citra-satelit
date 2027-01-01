"""Audit spasial titik sawah dan pembangkit masker sawah GEE yang dapat diuji ulang."""

import pandas as pd

LOMBOK_TENGAH_BBOX = (115.50, -8.90, 116.40, -8.20)
LOMBOK_ISLAND_BBOX = (115.40, -9.00, 116.90, -8.10)


def audit_points(
    df: pd.DataFrame,
    lon_col: str = "lon",
    lat_col: str = "lat",
    bbox: tuple[float, float, float, float] = LOMBOK_TENGAH_BBOX,
    decimals: int = 6,
) -> dict:
    """Hitung ringkasan kualitas koordinat titik tanpa ketergantungan GIS berat."""
    lon = pd.to_numeric(df[lon_col], errors="coerce")
    lat = pd.to_numeric(df[lat_col], errors="coerce")
    xmin, ymin, xmax, ymax = bbox
    inside = lon.between(xmin, xmax) & lat.between(ymin, ymax)
    on_island = (
        lon.between(*(LOMBOK_ISLAND_BBOX[i] for i in (0, 2)))
        & lat.between(*(LOMBOK_ISLAND_BBOX[i] for i in (1, 3)))
    )
    rounded = pd.DataFrame({"lon": lon.round(decimals), "lat": lat.round(decimals)})
    n_rows = len(df)
    return {
        "n_rows": n_rows,
        "n_null": int((lon.isna() | lat.isna()).sum()),
        "n_zero": int(((lon == 0) & (lat == 0)).sum()),
        "n_outside_bbox": int((~inside).sum()),
        "share_outside_bbox": round(float((~inside).mean()), 6) if n_rows else 0.0,
        "n_outside_lombok_island": int((~on_island).sum()),
        "n_duplicate_coords": int(rounded.duplicated().sum()),
        "share_duplicate_coords": round(float(rounded.duplicated().mean()), 6) if n_rows else 0.0,
        "n_unique_coords": int(len(rounded.drop_duplicates())),
        "lon_min": float(lon.min()) if n_rows else None,
        "lon_max": float(lon.max()) if n_rows else None,
        "lat_min": float(lat.min()) if n_rows else None,
        "lat_max": float(lat.max()) if n_rows else None,
    }


def coordinate_overlap(
    left: pd.DataFrame,
    right: pd.DataFrame,
    lon_col: str = "lon",
    lat_col: str = "lat",
    decimals: int = 6,
) -> dict:
    """Bandingkan himpunan koordinat dua tabel titik."""
    def key_set(df: pd.DataFrame) -> set[tuple[float, float]]:
        lon = pd.to_numeric(df[lon_col], errors="coerce").round(decimals)
        lat = pd.to_numeric(df[lat_col], errors="coerce").round(decimals)
        valid = lon.notna() & lat.notna()
        return set(zip(lon[valid].tolist(), lat[valid].tolist()))

    a, b = key_set(left), key_set(right)
    return {
        "left_unique": len(a),
        "right_unique": len(b),
        "intersection": len(a & b),
        "left_only": len(a - b),
        "right_only": len(b - a),
    }


def build_sawah_mask_gee(
    geom,
    elev_max: float = 300,
    slope_max: float = 8,
    rentang_vh_min: float = 3.0,
    start: str = "2022-01-01",
    end: str = "2023-01-01",
):
    """Bangun masker sawah perkiraan di Earth Engine sesuai desain notebook 04."""
    import ee

    wc = ee.ImageCollection("ESA/WorldCover/v200").first().select("Map")
    cropland = wc.eq(40)
    srtm = ee.Image("USGS/SRTMGL1_003")
    datar = srtm.select("elevation").lt(elev_max).And(ee.Terrain.slope(srtm).lt(slope_max))
    vh_tahunan = (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterBounds(geom)
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.eq("orbitProperties_pass", "ASCENDING"))
        .filterDate(start, end)
        .select("VH")
    )
    pct = vh_tahunan.reduce(ee.Reducer.percentile([10, 90]))
    dinamis = pct.select("VH_p90").subtract(pct.select("VH_p10")).gt(rentang_vh_min)
    return cropland.And(datar).And(dinamis).unmask(0).rename("sawah").toInt().clip(geom)


def sample_sawah_points_gee(
    geom,
    sawah,
    n_titik: int = 300,
    scale: int = 20,
    seed: int = 42,
    enforce_limit: bool = True,
):
    """Ambil titik dari masker sawah; secara default membatasi hasil ke n_titik."""
    import ee

    fc = sawah.stratifiedSample(
        numPoints=n_titik,
        classBand="sawah",
        region=geom,
        scale=scale,
        seed=seed,
        classValues=[1],
        classPoints=[n_titik],
        geometries=True,
        tileScale=4,
    )
    return fc.limit(n_titik) if enforce_limit else fc
