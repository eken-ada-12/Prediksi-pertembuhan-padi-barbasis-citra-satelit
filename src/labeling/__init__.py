"""Generator label proksi gagal tumbuh padi berbasis anomali NDVI musiman.

Ambang dan jendela berikut mempertahankan nilai baseline notebook 04 tanpa perubahan.
"""

import numpy as np
import pandas as pd

from src.utils.paths import PROCESSED_DIR

BULAN_FITUR = (11, 12, 1)
BULAN_LABEL = (2, 3, 4)
MIN_OBS_LABEL = 2
MIN_MUSIM_BASE = 3
Z_BATAS = -1.0
PCT_BATAS = -0.20
ABS_BATAS = None
LABEL_INPUT_FILE = PROCESSED_DIR / "fitur_bulanan_sawah_2019_2025.csv"
LABEL_OUTPUT_FILE = PROCESSED_DIR / "dataset_model_padi.csv"

REQUIRED_COLUMNS = ("id_titik", "tahun", "bulan", "ndvi_mean")


def check_label_readiness(
    df: pd.DataFrame | None = None,
    path=LABEL_INPUT_FILE,
) -> dict:
    """Periksa kesiapan input label tanpa menghitung label final."""
    file_exists = path.is_file()
    columns_ok = df is not None and all(c in df.columns for c in REQUIRED_COLUMNS)
    ndvi_variation = False
    n_obs_ok = False
    if columns_ok:
        ndvi = pd.to_numeric(df["ndvi_mean"], errors="coerce")
        ndvi_variation = bool(ndvi.notna().any() and ndvi.min() != ndvi.max())
        n_obs_ok = "n_obs_ndvi" in df.columns and bool(pd.to_numeric(df["n_obs_ndvi"], errors="coerce").max() > 1)
    return {
        "input_file": str(path),
        "input_file_exists": file_exists,
        "dataframe_provided": df is not None,
        "required_columns_present": columns_ok,
        "ndvi_has_variation": ndvi_variation,
        "buffer_observations_gt_1": n_obs_ok,
        "execution_status": "deferred",
        "reason": "Menunggu perbaikan titik sawah dan ekstraksi NDVI buffer 20 m; ambang baseline tidak diubah.",
    }


def compute_proxy_labels(
    df: pd.DataFrame,
    confirm_inputs_ready: bool = False,
    bulan_fitur: tuple[int, ...] = BULAN_FITUR,
    bulan_label: tuple[int, ...] = BULAN_LABEL,
    min_obs_label: int = MIN_OBS_LABEL,
    min_musim_base: int = MIN_MUSIM_BASE,
    z_batas: float = Z_BATAS,
    pct_batas: float = PCT_BATAS,
    abs_batas: float | None = ABS_BATAS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hitung label proksi mengikuti logika notebook 04 sel 10 persis."""
    if not confirm_inputs_ready:
        raise RuntimeError(
            "Perhitungan label ditunda sesuai keputusan pengguna. "
            "Perbaiki titik sawah dan NDVI terlebih dahulu, lalu panggil dengan confirm_inputs_ready=True."
        )

    work = df.copy()
    if "id_titik" not in work.columns:
        work["id_titik"] = work["lat"].round(6).astype(str) + "_" + work["lon"].round(6).astype(str)
    work["tanggal"] = pd.to_datetime(dict(year=work["tahun"], month=work["bulan"], day=1))
    work = work.sort_values(["id_titik", "tanggal"]).reset_index(drop=True)

    work["ndvi_asli"] = work["ndvi_mean"].notna()
    work["ndvi_isi"] = work.groupby("id_titik")["ndvi_mean"].transform(
        lambda s: s.interpolate(limit=2, limit_area="inside")
    )
    work["musim"] = np.where(work["bulan"] >= 11, work["tahun"], work["tahun"] - 1)
    work = work[work["bulan"].isin(list(bulan_fitur) + list(bulan_label))].copy()

    fit = (
        work[work["bulan"].isin(bulan_fitur)]
        .groupby(["id_titik", "musim"])
        .agg(
            ndvi_awal_mean=("ndvi_isi", "mean"),
            ndvi_awal_min=("ndvi_isi", "min"),
            vh_awal_mean=("vh_mean", "mean"),
            vv_awal_mean=("vv_mean", "mean"),
            hujan_awal=("hujan_total", "sum"),
            hari_kering_awal=("hari_kering", "sum"),
            n_bulan_fitur=("bulan", "nunique"),
        )
        .reset_index()
    )
    fit = fit[fit["n_bulan_fitur"] == len(bulan_fitur)]

    lab = (
        work[work["bulan"].isin(bulan_label)]
        .groupby(["id_titik", "musim"])
        .agg(
            ndvi_puncak=("ndvi_isi", "max"),
            ndvi_integral=("ndvi_isi", "sum"),
            n_obs_label=("ndvi_asli", "sum"),
            n_bulan_label=("bulan", "nunique"),
        )
        .reset_index()
    )
    lab = lab[lab["n_bulan_label"] == len(bulan_label)]
    lab.loc[lab["n_obs_label"] < min_obs_label, ["ndvi_puncak", "ndvi_integral"]] = np.nan

    grouped = lab.groupby("id_titik")["ndvi_puncak"]
    lab["n_musim_valid"] = grouped.transform("count")
    lab["ndvi_puncak_rata"] = grouped.transform("mean")
    lab["ndvi_puncak_sd"] = grouped.transform("std")
    lab["anomali_pct"] = (lab["ndvi_puncak"] - lab["ndvi_puncak_rata"]) / lab["ndvi_puncak_rata"]
    lab["z_ndvi"] = (lab["ndvi_puncak"] - lab["ndvi_puncak_rata"]) / lab["ndvi_puncak_sd"]

    gagal = (lab["anomali_pct"] <= pct_batas) & (lab["z_ndvi"] <= z_batas)
    if abs_batas is not None:
        gagal = gagal | (lab["ndvi_puncak"] < abs_batas)
    valid = lab["ndvi_puncak"].notna() & (lab["n_musim_valid"] >= min_musim_base)
    lab["label_gagal"] = np.where(valid, gagal.astype(float), np.nan)

    kolom_meta = [c for c in ["id_titik", "lon", "lat", "kecamatan", "desa", "elevasi"] if c in work.columns]
    meta = work.groupby("id_titik")[kolom_meta[1:]].first().reset_index()
    data_model = fit.merge(lab, on=["id_titik", "musim"], how="inner").merge(meta, on="id_titik", how="left")
    return data_model.dropna(subset=["label_gagal"]).reset_index(drop=True), lab


def sensitivity_grid(
    lab: pd.DataFrame,
    valid: pd.Series,
    pct_values: tuple[float, ...] = (-0.10, -0.15, -0.20, -0.30),
    z_values: tuple[float, ...] = (-0.5, -1.0, -1.5),
) -> pd.DataFrame:
    """Tabel sensitivitas proporsi label=1 terhadap pergeseran ambang."""
    rows = []
    for pct in pct_values:
        for z in z_values:
            flag = ((lab["anomali_pct"] <= pct) & (lab["z_ndvi"] <= z))[valid]
            rows.append(
                {"pct_batas": pct, "z_batas": z, "proporsi_gagal": round(float(flag.mean()), 3) if len(flag) else None}
            )
    return pd.DataFrame(rows).pivot(index="pct_batas", columns="z_batas", values="proporsi_gagal")
