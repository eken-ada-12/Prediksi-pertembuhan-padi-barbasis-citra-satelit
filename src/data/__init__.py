"""Kumpulan berkas data kanonik dalam direktori data/ standar."""

from src.utils.paths import GEE_RESULTS_DIR, INTERIM_DIR, PROCESSED_DIR, RAW_DIR

DATASETS = {
    "data_sawah_lombok": RAW_DIR / "data_sawah_lombok.csv",
    "titik_sawah_mentah": INTERIM_DIR / "titik_sawah_mentah.csv",
    "s1_vh_vv_lombok_tengah": INTERIM_DIR / "s1_vh_vv_lombok_tengah.csv",
    "fitur_bulanan_2021_2025_revisi": PROCESSED_DIR / "fitur_bulanan_2021_2025_revisi.csv",
    "fitur_musiman_titik_2021_2025": PROCESSED_DIR / "fitur_musiman_titik_2021_2025.csv",
    "chirps_harian": GEE_RESULTS_DIR / "chirps_harian.csv",
    "chirps_mingguan": GEE_RESULTS_DIR / "chirps_mingguan.csv",
    "gabungan_ndvi_s1_bulanan": GEE_RESULTS_DIR / "gabungan_ndvi_s1_bulanan.csv",
    "ndvi_s2_bulanan": GEE_RESULTS_DIR / "ndvi_s2_bulanan.csv",
    "s1_ascending_jumlah_per_bulan": GEE_RESULTS_DIR / "s1_ascending_jumlah_per_bulan.csv",
    "s1_bulanan_descending": GEE_RESULTS_DIR / "s1_bulanan_descending.csv",
    "s1_descending_jumlah_per_bulan": GEE_RESULTS_DIR / "s1_descending_jumlah_per_bulan.csv",
    "s1_vh_vv_per_tanggal": GEE_RESULTS_DIR / "s1_vh_vv_per_tanggal.csv",
    "s1_vh_vv_per_tanggal_ascending": GEE_RESULTS_DIR / "s1_vh_vv_per_tanggal_ascending.csv",
    "uji_hujan_vh": GEE_RESULTS_DIR / "uji_hujan_vh.csv",
}
