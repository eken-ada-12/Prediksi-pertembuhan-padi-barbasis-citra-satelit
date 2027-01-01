# Kamus Data — Prediksi Pertumbuhan Padi di Lombok Tengah

Dokumen ini mendeskripsikan 15 dataset CSV aktif dalam struktur `data/` setelah refactoring. Inventaris mesin dapat dibaca pada `outputs/tables/audit_dataset_inventory.csv`; checksum baseline pada `outputs/tables/audit_checksum_baseline.csv`.

## 1. Konvensi Umum

- Koordinat: derajat desimal `EPSG:4326` (`lon`/`longitude` = sumbu X, `lat`/`latitude` = sumbu Y, negatif untuk lintang selatan).
- Backscatter Sentinel-1: desibel (dB).
- Curah hujan CHIRPS: milimeter (mm).
- NDVI/NDII: indeks tak berdimensi pada rentang teoretis `[-1, 1]`.
- `NaN`: tidak ada observasi valid (awan, di luar jangkauan, atau placeholder label yang belum dihitung).
- Semua CSV dibaca melalui `src.data.load_data.load_dataset(kunci)` atau path dari `src.utils.paths`.

## 2. `data/raw/`

### `data_sawah_lombok.csv` — 100 × 3
| Kolom | Tipe | Satuan | Keterangan |
|---|---|---|---|
| `Longitude`, `Latitude` | float | ° | 100 koordinat unik, 116.1009–116.4973°E, -8.8897–-8.5020°S; 25 titik di luar bbox perkiraan Lombok Tengah, 0 di luar pulau Lombok |
| `NDVI` | float | — | **100% `NaN`**; kolom tidak berisi informasi |

Asal-usul dan posisi dalam pipeline **belum terverifikasi**; tidak direferensikan oleh notebook mana pun. Jangan dipakai sebagai fitur maupun label.

## 3. `data/interim/`

### `titik_sawah_mentah.csv` — 600 × 3
| Kolom | Tipe | Keterangan |
|---|---|---|
| `id_titik` | str | `T0000`–`T0599` |
| `lon`, `lat` | float | Titik kandidat sawah dari `stratifiedSample` (WorldCover 40 + elevasi < 300 m + slope < 8° + rentang VH p90−p10 > 3 dB; `seed=42`) |

Catatan audit: 600 titik unik meskipun `N_TITIK = 300`; 64/600 (10,67%) berada di luar bbox perkiraan Lombok Tengah; **0 koordinat irisan** dengan tabel fitur bulanan maupun musiman yang ada.

### `s1_vh_vv_lombok_tengah.csv` — 27 × 3
| Kolom | Tipe | Satuan | Keterangan |
|---|---|---|---|
| `tanggal` | str (ISO) | — | 2025-11-02–2026-04-26 |
| `VH`, `VV` | float | dB | Rata-rata S1 *descending* pada cropland kabupaten |

Identik secara byte dengan `data/interim/hasil_gee/s1_vh_vv_per_tanggal.csv`.

### `data/interim/hasil_gee/` — 10 CSV agregat kabupaten
| Berkas | Baris × Kolom | Kolom utama | Periode / catatan |
|---|---|---|---|
| `ndvi_s2_bulanan.csv` | 5 × 2 | `bulan`, `ndvi_rata2` | 2025-12–2026-04; 2026-02 `NaN` (awan 98,2–100%) |
| `s1_bulanan_descending.csv` | 5 × 5 | `bulan`, `n_citra`, `VV_dB`, `VH_dB`, `VH_minus_VV_dB` | Komposit mean S1 *descending* |
| `gabungan_ndvi_s1_bulanan.csv` | 5 × 6 | `bulan`, `ndvi_rata2`, `n_citra`, `VV_dB`, `VH_dB`, `VH_minus_VV_dB` | Gabungan S2 + S1 |
| `s1_vh_vv_per_tanggal.csv` | 27 × 3 | `tanggal`, `VH`, `VV` | S1 *descending*; duplikat `s1_vh_vv_lombok_tengah.csv` |
| `s1_vh_vv_per_tanggal_ascending.csv` | 15 × 3 | `tanggal`, `VH`, `VV` | S1 *ascending*, 2025-11-11–2026-04-28 |
| `chirps_harian.csv` | 181 × 2 | `tanggal`, `hujan_mm` | 2025-11-01–2026-04-30, skala 5.566 m |
| `chirps_mingguan.csv` | 26 × 2 | `tanggal`, `hujan_mm` | `resample('7D').sum()` dari harian |
| `uji_hujan_vh.csv` | 27 × 6 | `tanggal`, `VH`, `VV`, `hujan_3hari`, `VH_tren`, `VH_sisa` | Spearman `rho=0,27`, `p=0,172` (tidak signifikan) |
| `s1_descending_jumlah_per_bulan.csv` | 10 × 13 | `tahun`, `1`–`12` | Ketersediaan citra 2017–2026 |
| `s1_ascending_jumlah_per_bulan.csv` | 10 × 13 | `tahun`, `1`–`12` | Ketersediaan citra 2017–2026 |

## 4. `data/processed/`

### `fitur_bulanan_2021_2025_revisi.csv` — 18.000 × 16
300 titik acak seluruh kabupaten (`randomPoints`, `seed=42`, tanpa `mask_crop`) × 60 bulan (Jan 2021–Des 2025).

| Kolom | Tipe | Satuan | Keterangan |
|---|---|---|---|
| `tahun`, `bulan`, `tanggal` | int, int, str | — | Tanggal awal bulan |
| `kecamatan`, `desa` | str | — | Placeholder `Tidak_Diketahui` |
| `lat`, `lon` | float | ° | 300 koordinat unik setelah pembulatan 6 desimal |
| `elevasi` | float | m | SRTM; maksimum 2.261 m (bukan sawah dataran rendah) |
| `ndvi_mean`, `ndvi_max`, `ndvi_min` | float | — | S2 SR Harmonized, skala 10 m; 1.729 `NaN` (9,61%); 688 nilai < 0 (min `-1,0`); **100% grup `mean=max=min`** |
| `vh_mean`, `vv_mean` | float | dB | S1 *ascending* |
| `hujan_total` | float | mm | CHIRPS bulanan |
| `hari_kering` | int | hari | Hari dengan hujan < 1 mm |
| `label_gagal` | float | — | **100% `NaN`** (placeholder) |

### `fitur_musiman_titik_2021_2025.csv` — 2.500 × 19
500 titik acak seluruh kabupaten × 5 musim tanam (Nov 2021–Mei 2022 s.d. Nov 2025–Mei 2026).

| Kolom | Tipe | Satuan | Keterangan |
|---|---|---|---|
| `tahun_mulai`, `bulan_mulai`, `tanggal_mulai`, `musim_ke` | int/str | — | Penanda musim 1–5 |
| `kecamatan`, `desa` | str | — | Placeholder `Titik_Acak` |
| `lat`, `lon` | float | ° | 500 koordinat unik; 0 irisan dengan `titik_sawah_mentah.csv` |
| `elevasi` | float | m | Maksimum 2.384 m |
| `ndvi_mean`, `ndvi_max`, `ndvi_min` | float | — | **100% grup `mean=max=min`**; min `-0,57476`, max `0,90183`, rata-rata `0,5610` |
| `vh_mean`, `vv_mean` | float | dB | S1 *ascending* |
| `hujan_total` | float | mm | Total musiman |
| `hari_kering` | int | hari | Hari kering musiman |
| `hujan_musim_hujan`, `hujan_musim_kemarau` | float | mm | Nov–Mar dan Apr |
| `label_gagal` | float | — | **100% `NaN`** (placeholder) |

## 5. Dataset yang Dirancang namun Belum Ada

| Berkas | Lokasi kanonik | Status |
|---|---|---|
| `batas_kecamatan_lombok_tengah.shp` | `data/raw/` | Tidak tersedia; diperlukan `04_proxy_label_pipeline.ipynb` sel 6 |
| `checkpoint_fitur_sampai_<tahun>.csv` | `data/interim/` | Belum dibuat (sel 8 belum dieksekusi) |
| `fitur_bulanan_sawah_2019_2025.csv` | `data/processed/` | Belum dibuat; input wajib `CSV_FITUR` pada sel 10 |
| `dataset_model_padi.csv` | `data/processed/` | Belum dibuat; label ditunda sampai NDVI & titik sawah diperbaiki |
