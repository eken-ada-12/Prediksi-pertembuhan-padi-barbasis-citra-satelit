# Metodologi — Prediksi Pertumbuhan Padi di Lombok Tengah

## 1. Prinsip Refactoring

- Struktur mengikuti konvensi proyek Data Science/ML: `data/{raw,interim,processed}`, `notebooks/`, `src/`, `outputs/`, `docs/`.
- Semua path didefinisikan sekali di `src/utils/paths.py` berbasis `Path(__file__).resolve().parents[2]`; notebook menambahkan root proyek ke `sys.path` pada sel kode pertama.
- Dataset asli **tidak diubah**: 15 SHA256 diverifikasi identik sebelum dan sesudah relokasi (`outputs/tables/audit_checksum_baseline.csv`, `src/utils/validation.py::validate_csv_checksums`).
- Modul `ee`, `geemap`, dan `geopandas` diimpor secara *lazy* di dalam fungsi GEE agar audit lokal dapat dijalankan pada lingkungan tanpa paket geospasial.
- Keputusan pengguna yang dipertahankan: **tanpa eksekusi GEE ulang**, **tanpa pembuatan CSV NDVI baru**, **tanpa perubahan ambang label**, dan **perhitungan label final ditunda**.

## 2. Peta Notebooks dan Modul

| Notebook | Fungsi | Modul pendukung |
|---|---|---|
| `01_sentinel2_ndii_exploration.ipynb` | Eksplorasi NDII Juni 2024; ekspor Drive gagal (`insufficient authentication scopes`) | `src/utils/paths.py` |
| `02_regional_multisensor_timeseries.ipynb` | Agregasi kabupaten: GAUL, WorldCover, S1/S2, CHIRPS; menghasilkan 10 CSV `data/interim/hasil_gee/` + duplikat `data/interim/s1_vh_vv_lombok_tengah.csv` | `src/data/load_data.py` |
| `03_spatiotemporal_feature_extraction.ipynb` | `randomPoints` 500/300 tanpa `mask_crop`; menghasilkan tabel fitur musiman & bulanan | `src/data/load_data.py`, `src/features/ndvi_extraction.py` |
| `04_proxy_label_pipeline.ipynb` | Masker sawah 3 syarat, `titik_sawah_mentah.csv`, rancangan *spatial join*, NDVI buffer 20 m, label proksi, uji sensitivitas | `src/preprocessing/spatial_validation.py`, `src/features/ndvi_extraction.py`, `src/labeling/proxy_label.py` |

Fungsi utama di `src/`:
- `src/preprocessing/spatial_validation.py`: `audit_points`, `coordinate_overlap`, `build_sawah_mask_gee`, `sample_sawah_points_gee(enforce_limit=True)`.
- `src/features/ndvi_extraction.py`: `mask_clouds_gee`, `add_ndvi_gee`, `s2_ndvi_collection_gee`, `extract_monthly_ndvi_gee`, `audit_ndvi_quality`.
- `src/labeling/proxy_label.py`: `check_label_readiness`, `compute_proxy_labels(confirm_inputs_ready=False)`, `sensitivity_grid`.
- `src/utils/validation.py`: `validate_csv_checksums`, `validate_notebooks`, `scan_sensitive_info`, `audit_project`.

## 3. Rantai Proses Target (Reproducible)

1. **Wilayah & masker sawah.** `FAO/GAUL/2015/level2` (`ADM0_NAME='Indonesia'`, `ADM2_NAME='Lombok Tengah'`) → `ESA/WorldCover/v200` kelas 40 → `USGS/SRTMGL1_003` elevasi < 300 m & slope < 8° → `COPERNICUS/S1_GRD` *ascending* 2022 `VH_p90 - VH_p10 > 3 dB`. `build_sawah_mask_gee` mereproduksi logika ini; `sample_sawah_points_gee` membatasi `stratifiedSample` ke `N_TITIK = 300` (`seed=42`, `scale=20`, `tileScale=4`) untuk mengatasi keluaran 600 titik pada notebook lama.
2. **Identitas spasial titik.** `data/raw/batas_kecamatan_lombok_tengah.shp` (belum tersedia) → *spatial join* `within` + `sjoin_nearest` maks 500 m dalam UTM 50S (`EPSG:32750`) → `titik_sawah_kecamatan.csv`. Tidak boleh menyambung `titik_sawah_mentah.csv` ke tabel fitur lama: irisan koordinatnya **0**.
3. **Ekstraksi NDVI per titik (perbaikan).** `COPERNICUS/S2_SR_HARMONIZED`, masker `SCL` kelas 3/8/9/10/11, `NDVI = (B8−B4)/(B8+B4)`, komposit median bulanan, `geometry().buffer(BUFFER_M=20)`, `reduceRegion` pada skala 10 m menghasilkan `ndvi_mean`, `ndvi_median`, `ndvi_min`, `ndvi_max`, serta `n_obs_ndvi` dari jumlah citra valid. Ini menggantikan ekstraksi satu piksel yang menghasilkan `mean=max=min` pada 100% grup.
4. **Fitur tambahan.** S1 *ascending* `VH`/`VV` (dB) pada buffer yang sama; CHIRPS `UCSB-CHG/CHIRPS/DAILY` untuk `hujan_total` dan `hari_kering`; `USGS/SRTMGL1_003` untuk `elevasi`. Semua disimpan per `(id_titik, tahun, bulan)` ke `data/processed/fitur_bulanan_sawah_2019_2025.csv` dengan checkpoint per tahun di `data/interim/`.
5. **Label proksi (ditunda).** Lihat §4; hanya dijalankan setelah langkah 1–3 tervalidasi dan dipanggil dengan `confirm_inputs_ready=True`.

## 4. Definisi Label Proksi (Baseline Tidak Diubah)

- Musim tanam `t`: November tahun `t` s.d. April tahun `t+1` (`musim = tahun` jika `bulan >= 11`, else `tahun - 1`).
- Jendela fitur `BULAN_FITUR = [11, 12, 1]`; jendela label `BULAN_LABEL = [2, 3, 4]` (pemisahan waktu untuk mencegah kebocoran data).
- Celah NDVI diisi interpolasi linear maksimal 2 bulan berurutan, hanya di antara dua observasi asli (`ndvi_isi`, `limit=2`, `limit_area='inside'`); `ndvi_asli` menandai observasi asli.
- Agregasi fitur: `ndvi_awal_mean`, `ndvi_awal_min`, `vh_awal_mean`, `vv_awal_mean`, `hujan_awal`, `hari_kering_awal`, `n_bulan_fitur` (wajib = 3).
- Indikator label: `ndvi_puncak`, `ndvi_integral`, `n_obs_label`, `n_bulan_label` (wajib = 3); jika `n_obs_label < MIN_OBS_LABEL = 2`, indikator ditetapkan `NaN`.
- Baseline per titik dari `ndvi_puncak`: `n_musim_valid`, `ndvi_puncak_rata`, `ndvi_puncak_sd` (minimal `MIN_MUSIM_BASE = 3` musim valid).
- `anomali_pct = (ndvi_puncak - rata) / rata`, `z_ndvi = (ndvi_puncak - rata) / sd`.
- `label_gagal = 1` bila `anomali_pct <= PCT_BATAS (-0,20)` **dan** `z_ndvi <= Z_BATAS (-1,0)` (`ABS_BATAS = None`); `NaN` bila baseline tidak memenuhi syarat.
- `sensitivity_grid` mereproduksi matriks `pct ∈ {-0,10,-0,15,-0,20,-0,30}` × `z ∈ {-0,5,-1,0,-1,5}` pada `04_proxy_label_pipeline.ipynb` sel 12.

## 5. Audit Kualitas dan Validasi Akhir

Perintah audit lokal:
```bash
python -c "from src.utils.validation import audit_project; print(audit_project())"
```

Tabel yang dihasilkan (`outputs/tables/`): `audit_dataset_inventory.csv`, `audit_sawah_points.csv`, `audit_coordinate_overlap.csv`, `audit_ndvi_quality.csv`, `audit_label_readiness.csv`, `audit_checksum_baseline.csv`.

Ringkasan temuan:
- `titik_sawah_mentah.csv`: 600 titik (≠ 300), 64/600 di luar bbox perkiraan, 0 duplikat, 0 irisan dengan tabel fitur existing.
- NDVI: 100% grup degenerasi satu piksel pada kedua tabel fitur; 9,61% `NaN` bulanan; 688 nilai < 0 (min `-1,0`) → wajib ekstraksi ulang dengan buffer 20 m dan pemeriksaan outlier.
- Label: `label_gagal` 100% `NaN`; `fitur_bulanan_sawah_2019_2025.csv` dan `dataset_model_padi.csv` belum ada; `check_label_readiness` mengembalikan `execution_status = deferred`.
- Keamanan: `scan_sensitive_info` mengembalikan 0 temuan pada pohon kerja; kredensial di riwayat Git `ab41ea4` tetap memerlukan rotasi manual.

## 6. Lingkup yang Belum Dilakukan

Sesuai batasan tugas: tidak ada pelatihan model (Logistic Regression, Random Forest, XGBoost, LightGBM), tidak ada eksekusi ulang GEE/ekspor CSV NDVI baru, tidak ada integrasi ENSO/IOD, dan tidak ada peta risiko. Semua merupakan tahap lanjutan setelah kurasi titik sawah dan perbaikan NDVI selesai.
