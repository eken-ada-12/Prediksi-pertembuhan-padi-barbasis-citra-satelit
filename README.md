# Prediksi Pertumbuhan Padi Berbasis Citra Satelit di Lombok Tengah

## 1. Judul Proyek

**Prediksi Pertumbuhan Padi Berbasis Citra Satelit di Lombok Tengah** — proyek penelitian tahap awal untuk membangun sistem peringatan dini risiko penurunan pertumbuhan padi berbasis data penginderaan jauh dan indikator iklim dengan pendekatan *Machine Learning*. Fokus wilayah adalah Kabupaten Lombok Tengah, Provinsi Nusa Tenggara Barat.

Repository ini telah direfaktor menjadi struktur proyek Data Science/ML yang terorganisasi (`data/`, `notebooks/`, `src/`, `outputs/`, `docs/`), berisi eksplorasi Google Earth Engine (GEE), 15 CSV hasil ekstraksi fitur titik dan agregasi wilayah dengan checksum terverifikasi, modul Python siap GEE, tabel audit kualitas data, serta rancangan pipeline pembentukan label proksi yang belum dieksekusi penuh pada data asli.

## 2. Latar Belakang

Pemantauan pertumbuhan padi secara konvensional melalui observasi lapang memiliki keterbatasan dari segi cakupan spasial, frekuensi, dan biaya. Citra satelit multitemporal menyediakan pengamatan yang konsisten dan berulang: Sentinel-2 (optik, misalnya NDVI) merepons vibrasi dan kehijauan kanopi, sementara Sentinel-1 (SAR, polarisasi VV/VH) tetap dapat mengamati permukaan saat tertutup awan serta sensitif terhadap perubahan struktur tanaman dan genangan. Curah hujan CHIRPS melengkapi konteks agronomik terhadap dinamika vegetasi.

Di Lombok Tengah, musim hujan berlangsung sekitar November–April dengan periode kritis fase vegetatif hingga menjelang panen. Kombinasi deret waktu citra satelit dan iklim berpotensi mengidentifikasi anomali pertumbuhan lebih awal, sehingga dapat menjadi dasar sistem peringatan dini. Penelitian ini masih pada tahap konstruksi data dan belum menghasilkan model prediktif tervalidasi.

## 3. Tujuan Proyek

Tujuan analisis awal yang dapat dibuktikan dari workspace ini adalah:

1. Menyiapkan batas wilayah Kabupaten Lombok Tengah dan masker lahan pertanian (cropland) di GEE.
2. Mengekstraksi deret waktu Sentinel-1 (VH, VV), Sentinel-2 (NDVI, NDII), dan CHIRPS pada tingkat kabupaten maupun titik sampel.
3. Menyusun dataset fitur bulanan dan musiman per titik untuk periode 2021–2025.
4. Merancang prosedur pembentukan label proksi penurunan pertumbuhan berbasis anomali NDVI fase puncak dengan pemisahan jendela waktu fitur dan label (*anti-leakage*).

Arah pengembangan selanjutnya (belum terimplementasi) adalah integrasi indikator ENSO/IOD, penyusunan dataset model final, pelatihan dan evaluasi Logistic Regression, Random Forest, XGBoost, serta LightGBM, validasi lintas musim/wilayah, analisis faktor risiko, dan pemetaan risiko di Lombok Tengah.

## 4. Sumber dan Struktur Data

Seluruh data merupakan berkas CSV hasil ekspor/ekstraksi Google Earth Engine dan tabel lokal. Dependensi Python dideklarasikan pada `requirements.txt`, konfigurasi lingkungan pada `.env.example`, dan kode sumber terstruktur di `src/`. Tabel berikut merangkum 15 dataset CSV aktif yang telah dipindahkan ke `data/raw/`, `data/interim/`, dan `data/processed/`; pemetaan path lengkap ada pada §6 dan inventaris checksum ada pada `outputs/tables/audit_dataset_inventory.csv`. Tiga berkas checkpoint CSV duplikat serta berkas eksploratif/checkpoint yang disetujui telah dihapus tanpa mengubah isi dataset aktif (multiset SHA256 identik sebelum dan sesudah pemindahan).

### 4.1 Dataset pada root workspace

| Berkas | Format | Baris × Kolom | Variabel utama | Periode | Fungsi dalam pipeline |
|---|---|---|---|---|---|
| `data_sawah_lombok.csv` | CSV | 100 × 3 | `Longitude`, `Latitude`, `NDVI` | Tidak terverifikasi | Kumpulan 100 koordinat (116.1009–116.4973°E; -8.8897–-8.5020°S). Kolom `NDVI` bernilai `NaN` pada seluruh 100 baris; tidak direferensikan oleh notebook mana pun, sehingga asal-usul dan posisinya dalam alur kerja **belum terverifikasi**. |
| `titik_sawah_mentah.csv` | CSV | 600 × 3 | `id_titik` (`T0000`–`T0599`), `lon`, `lat` | Masker S1 tahun 2022 | Titik kandidat sawah dari `pipeline_label_proksi_padi.ipynb` (sel 4): `stratifiedSample` pada masker gabungan WorldCover kelas 40, elevasi < 300 m, kemiringan < 8°, dan rentang VH persentil 10–90 > 3 dB; `seed=42`. Parameter `N_TITIK = 300`, namun output aktual 600 titik unik. |
| `s1_vh_vv_lombok_tengah.csv` | CSV | 27 × 3 | `tanggal`, `VH`, `VV` (dB) | 2025-11-02 s/d 2026-04-26 | Deret waktu backscatter Sentinel-1 *descending* yang dirata-rata pada masker cropland kabupaten. Isi **identik** dengan `hasil_gee/s1_vh_vv_per_tanggal.csv`; ditulis oleh `Untitled2.ipynb` sel 15. |
| `fitur_musiman_titik_2021_2025.csv` | CSV | 2.500 × 19 | `tahun_mulai`, `bulan_mulai`, `tanggal_mulai`, `musim_ke`, `kecamatan`, `desa`, `lat`, `lon`, `elevasi`, `ndvi_mean`, `ndvi_max`, `ndvi_min`, `vh_mean`, `vv_mean`, `hujan_total`, `hari_kering`, `hujan_musim_hujan`, `hujan_musim_kemarau`, `label_gagal` | 5 musim tanam: Nov 2021–Mei 2022 hingga Nov 2025–Mei 2026 | Fitur agregat per musim dari 500 titik acak × 5 musim, dihasilkan `Untitled3.ipynb` sel 1. `kecamatan`/`desa` berisi `Titik_Acak`; `label_gagal` seluruhnya `NaN`. |
| `fitur_bulanan_2021_2025_revisi.csv` | CSV | 18.000 × 16 | `tahun`, `bulan`, `tanggal`, `kecamatan`, `desa`, `lat`, `lon`, `elevasi`, `ndvi_mean`, `ndvi_max`, `ndvi_min`, `vh_mean`, `vv_mean`, `hujan_total`, `hari_kering`, `label_gagal` | Jan 2021–Des 2025 (60 bulan) | Fitur bulanan 300 titik acak × 60 bulan, dihasilkan `Untitled3.ipynb` sel 3. `kecamatan`/`desa` berisi `Tidak_Diketahui`; 1.729 nilai NDVI `NaN` (9,61%); `label_gagal` seluruhnya `NaN`. |

### 4.2 Dataset pada `data/interim/hasil_gee/`

Semua berkas pada folder ini ditulis oleh `02_regional_multisensor_timeseries.ipynb` (sel 15–20) menggunakan agregasi pada batas kabupaten Lombok Tengah (`FAO/GAUL/2015/level2`) yang dipotong dengan masker `ESA/WorldCover/v200` kelas 40 (luas cropland terhitung 38.193,94 ha pada sel 10).

| Berkas | Baris × Kolom | Variabel | Periode | Keterangan |
|---|---|---|---|---|
| `ndvi_s2_bulanan.csv` | 5 × 2 | `bulan`, `ndvi_rata2` | 2025-12–2026-04 | Rata-rata NDVI bulanan di cropland; `2026-02` bernilai `NaN` karena seluruh citra tertutup awan (98–100%). |
| `s1_bulanan_descending.csv` | 5 × 5 | `bulan`, `n_citra`, `VV_dB`, `VH_dB`, `VH_minus_VV_dB` | 2025-12–2026-04 | Komposit mean Sentinel-1 *descending* per bulan. |
| `gabungan_ndvi_s1_bulanan.csv` | 5 × 6 | `bulan`, `ndvi_rata2`, `n_citra`, `VV_dB`, `VH_dB`, `VH_minus_VV_dB` | 2025-12–2026-04 | Gabungan NDVI S2 dan backscatter S1 bulanan. |
| `s1_vh_vv_per_tanggal.csv` | 27 × 3 | `tanggal`, `VH`, `VV` | 2025-11-02–2026-04-26 | Deret per tanggal S1 *descending*; duplikat `s1_vh_vv_lombok_tengah.csv`. |
| `s1_vh_vv_per_tanggal_ascending.csv` | 15 × 3 | `tanggal`, `VH`, `VV` | 2025-11-11–2026-04-28 | Deret per tanggal S1 *ascending*. |
| `chirps_harian.csv` | 181 × 2 | `hujan_mm`, `tanggal` | 2025-11-01–2026-04-30 | Curah hujan harian CHIRPS (`UCSB-CHG/CHIRPS/DAILY`) rata-rata kabupaten, skala 5.566 m. |
| `chirps_mingguan.csv` | 26 × 2 | `tanggal`, `hujan_mm` | 2025-11-01–2026-04-25 | Agregasi `resample('7D').sum()` dari `chirps_harian.csv`. |
| `uji_hujan_vh.csv` | 27 × 6 | `tanggal`, `VH`, `VV`, `hujan_3hari`, `VH_tren`, `VH_sisa` | 2025-11-02–2026-04-26 | Uji korelasi Spearman antara akumulasi hujan 3 hari dan sisa VH terhadap tren bergulir 5 titik; hasil pada sel 17: `rho=0,27`, `p=0,172` (tidak signifikan pada α = 0,05). |
| `s1_descending_jumlah_per_bulan.csv` | 10 × 13 | `tahun`, `1`–`12` | 2017–2026 | Matriks ketersediaan jumlah citra S1 *descending* per bulan. |
| `s1_ascending_jumlah_per_bulan.csv` | 10 × 13 | `tahun`, `1`–`12` | 2017–2026 | Matriks ketersediaan jumlah citra S1 *ascending* per bulan. |

Sumber citra dan data pendukung GEE yang digunakan langsung dalam kode: `COPERNICUS/S2_SR` dan `COPERNICUS/S2_SR_HARMONIZED`, `COPERNICUS/S1_GRD`, `UCSB-CHG/CHIRPS/DAILY`, `FAO/GAUL/2015/level2`, `ESA/WorldCover/v200`, serta `USGS/SRTMGL1_003`. Tidak ditemukan sumber data ENSO maupun IOD di seluruh notebook.

## 5. Metodologi dan Alur Analisis

Alur di bawah ini merekonstruksi urutan aktual berdasarkan isi sel notebook, bukan rencana masa depan. Nama notebook lama (`Untitled*.ipynb`, `pipeline_label_proksi_padi.ipynb`) dipetakan ke nama baru pada §6. Terdapat **dua jalur eksperimen yang belum sepenuhnya disatukan**: (A) eksplorasi agregat tingkat kabupaten pada `01_sentinel2_ndii_exploration.ipynb`–`02_regional_multisensor_timeseries.ipynb`, dan (B) ekstraksi fitur per titik pada `03_spatiotemporal_feature_extraction.ipynb` serta rancangan lanjutan pada `04_proxy_label_pipeline.ipynb`.

### 5.1 Data lokasi sawah dan wilayah

- `Untitled.ipynb` sel 1–2 dan `Untitled1.ipynb` sel 2–3 mendefinisikan titik pusat Praya `[116.29, -8.71]` dengan buffer 15 km.
- `Untitled2.ipynb` sel 3–8 mencoba mengambil batas kabupaten dari `FAO/GAUL/2015/level2`; filter `ADM1_NAME = 'Nusa Tenggara Barat'` menghasilkan 0 fitur karena penulisan resmi di GAUL adalah `'Nusatenggara Barat'`. Setelah koreksi menjadi `ADM0_NAME = 'Indonesia'` dan `ADM2_NAME = 'Lombok Tengah'`, diperoleh 1 fitur.
- Masker cropland dibuat dari `ESA/WorldCover/v200` kelas 40 (`Untitled2.ipynb` sel 10; `Untitled3.ipynb` sel 1 dan 3). Luas cropland dihitung 38.193,94 ha (`Untitled2.ipynb` sel 10).
- `Untitled3.ipynb` sel 1 dan 3 **membuat titik acak di seluruh geom kabupaten** (`ee.FeatureCollection.randomPoints`, `seed=42`, masing-masing 500 dan 300 titik); `mask_crop` didefinisikan tetapi tidak diterapkan pada pembangkitan titik. Konsekuensinya, sampel mencakup elevasi hingga 2.261 m (`fitur_bulanan_2021_2025_revisi.csv`) dan 2.384 m (`fitur_musiman_titik_2021_2025.csv`), bukan hanya sawah dataran rendah.
- `pipeline_label_proksi_padi.ipynb` sel 3–4 mengidentifikasi kelemahan tersebut dan merancang masker sawah 3 syarat (WorldCover 40 + elevasi < 300 m + slope < 8° + dinamika VH p90−p10 > 3 dB pada 2022), lalu mengambil titik via `stratifiedSample`. Output aktualnya adalah `titik_sawah_mentah.csv` (600 titik). Sel 5–6 merencanakan *spatial join* lokal ke batas kecamatan menggunakan GeoPandas, tetapi **gagal** karena berkas `batas_kecamatan_lombok_tengah.shp` tidak tersedia di workspace; `titik_sawah_kecamatan.csv` tidak pernah dibuat.

### 5.2 Pengolahan Sentinel-2

- `Untitled.ipynb` sel 1: komposit terbaik Juni 2024 dari `COPERNICUS/S2_SR` (awan < 20%), menghitung **NDII** `(B8−B11)/(B8+B11)`; nilai rata-rata pada buffer 15 km = `0,10926628870002936`. Sel 2–4 dan `Untitled1.ipynb` sel 1–4 mencoba mengekspor NDII tahunan 2024 ke Google Drive, namun seluruh percobaan gagal dengan `EEException: Request had insufficient authentication scopes`; **tidak ada CSV NDII di workspace**.
- `Untitled1.ipynb` sel 2–3 mendeteksi depresiasi `COPERNICUS/S2_SR` dan menggantinya dengan `COPERNICUS/S2_SR_HARMONIZED`.
- `Untitled2.ipynb` sel 9–11: masker awan berbasis band `SCL` (menyingkirkan kelas 3, 8, 9, 10, 11), menghitung **NDVI** `(B8−B4)/(B8+B4)`, komposit median per bulan untuk 2025-12–2026-04, dan rata-rata pada cropland. Februari 2026 menghasilkan `NaN` karena keenam citra memiliki tutupan awan 98,2–100%.
- `Untitled3.ipynb` sel 1 dan 3 serta `pipeline_label_proksi_padi.ipynb` sel 8: komposit median NDVI per musim/bulan per titik pada skala 10 m, dengan `mask_awan` yang sama. `pipeline_label_proksi_padi.ipynb` menambahkan `n_obs_ndvi` (jumlah pengamatan valid) dan penyangga `BUFFER_M = 20` m untuk mengatasi degenerasi statistik titik tunggal. Sel 8 ini **belum dieksekusi** (tanpa output tersimpan).

### 5.3 Pengolahan Sentinel-1

- `Untitled2.ipynb` sel 12–14 dan 18–20: `COPERNICUS/S1_GRD` mode `IW`, polarisasi `VV` dan `VH`, dipisahkan menurut `orbitProperties_pass` (*ascending*/*descending*). Komposit `mean()` per bulan pada masker cropland; turunan `VH_minus_VV` dihitung pada sel 13. Deret per tanggal dihitung dengan `ee.Reducer.mean()` dan digabung per tanggal (`groupby('tanggal').mean()`). Sel 18–19 memetakan ketersediaan citra 2017–2026; sel 21 mencoba ekstraksi 9 musim tanam (*ascending*) namun **gagal** dengan `EEException: Too many concurrent aggregations`, sehingga `hasil_gee/s1_ascending_bulanan_9musim.csv` tidak ada.
- `Untitled3.ipynb` sel 1, 3 dan `pipeline_label_proksi_padi.ipynb` sel 8: rata-rata `VH` dan `VV` dari komposit S1 *ascending* per musim/bulan pada setiap titik (skala 10 m).

### 5.4 Penyusunan fitur temporal dan integrasi CHIRPS

- Fitur **musiman** (`Untitled3.ipynb` sel 1): agregasi per musim Nov–Apr (`musim_ke` 1–5), meliputi `ndvi_mean/max/min`, `vh_mean`, `vv_mean`, `elevasi` (`USGS/SRTMGL1_003`), `hujan_total`, `hari_kering` (hari dengan hujan < 1 mm), `hujan_musim_hujan` (Nov–Mar), dan `hujan_musim_kemarau` (Apr).
- Fitur **bulanan** (`Untitled3.ipynb` sel 3): 60 bulan Jan 2021–Des 2025 × 300 titik, meliputi `ndvi_mean/max/min`, `vh_mean`, `vv_mean`, `elevasi`, `hujan_total`, dan `hari_kering`; `kecamatan` dan `desa` diisi placeholder `Tidak_Diketahui`.
- CHIRPS (`UCSB-CHG/CHIRPS/DAILY`) juga diintegrasikan pada tingkat kabupaten di `Untitled2.ipynb` sel 15 dan 17 (harian, mingguan, akumulasi 3 hari; uji Spearman terhadap sisa VH).
- **Integrasi ENSO dan IOD: tidak ditemukan implementasi** pada notebook maupun dataset mana pun.

### 5.5 Pembentukan label proksi dan persiapan dataset Machine Learning

- Kolom `label_gagal` pada `fitur_musiman_titik_2021_2025.csv` dan `fitur_bulanan_2021_2025_revisi.csv` diinisialisasi `np.nan` sebagai placeholder; **belum ada label yang dihitung** pada kedua dataset tersebut.
- `pipeline_label_proksi_padi.ipynb` sel 9–10 merancang label proksi: interpolasi linear celah NDVI maksimal 2 bulan (`ndvi_isi`), musim tanam `Nov(t)–Apr(t+1)`, jendela fitur `BULAN_FITUR = [11, 12, 1]` dan jendela label `BULAN_LABEL = [2, 3, 4]` (pemisahan waktu untuk mencegah kebocoran data), baseline per titik minimal `MIN_MUSIM_BASE = 3` musim valid, serta ambang `PCT_BATAS = -0.20` dan `Z_BATAS = -1.0`. Fitur agregat yang dirancang: `ndvi_awal_mean`, `ndvi_awal_min`, `vh_awal_mean`, `vv_awal_mean`, `hujan_awal`, `hari_kering_awal`, `n_bulan_fitur`; indikator label: `ndvi_puncak`, `ndvi_integral`, `n_obs_label`, `n_musim_valid`, `ndvi_puncak_rata`, `ndvi_puncak_sd`, `anomali_pct`, `z_ndvi`. Sel 12 merancang uji sensitivitas ambang.
- Catatan eksplisit pada sel 0 notebook tersebut: sel 1–4 **belum diuji di lingkungan penyusun**, dan sel 5–6 **hanya diuji pada data sintetis (bukan data asli)**. Sel 8, 10, dan 12 tidak memiliki output tersimpan, dan `CSV_FITUR = 'fitur_bulanan_sawah_2019_2025.csv'` tidak tersedia di workspace. Akibatnya `dataset_model_padi.csv`, `checkpoint_fitur_sampai_*.csv`, dan `fitur_bulanan_sawah_2019_2025.csv` **tidak ada**.
- **Tidak ada pelatihan model, evaluasi, analisis faktor risiko, atau peta risiko** dalam workspace ini.

### 5.6 Ringkasan status tahapan

| Tahapan | Status berdasarkan bukti |
|---|---|
| Batas wilayah & masker cropland | Selesai (GAUL + WorldCover; `Untitled2.ipynb` sel 7–10) |
| Lokasi sawah tervalidasi | **Belum selesai** — titik acak seluruh kabupaten; masker sawah baru dirancang (`titik_sawah_mentah.csv`, 600 titik tanpa verifikasi visual) |
| Ekstraksi Sentinel-1 (S1 GRD) | Selesai pada tingkat kabupaten dan titik (`Untitled2.ipynb`, `Untitled3.ipynb`, 15 CSV) |
| Ekstraksi Sentinel-2 (NDVI) | Selesai pada tingkat kabupaten dan titik; ekspor NDII gagal |
| Fitur temporal bulanan & musiman | Selesai (`fitur_bulanan_2021_2025_revisi.csv`, `fitur_musiman_titik_2021_2025.csv`) |
| Integrasi CHIRPS | Selesai pada tingkat kabupaten dan titik (harian, mingguan, bulanan, musiman) |
| Integrasi ENSO / IOD | **Belum ditemukan** |
| Label proksi risiko | **Baru rancangan**, belum dihitung pada data asli (`label_gagal` seluruhnya `NaN`) |
| Dataset final untuk ML | **Belum tersedia** (`dataset_model_padi.csv` tidak ada) |
| Pelatihan & evaluasi model | **Belum dilakukan** |

### 5.7 Status Ekstraksi NDVI per Titik: Keberhasilan Teknis vs Kelayakan Fitur

Perlu membedakan secara tegas dua hal yang sering tertukar:

**A. Keberhasilan ekstraksi secara teknis — TERBUKTI.** Rantai proses pengambilan NDVI per titik telah dijalankan hingga menghasilkan berkas CSV:
- Pembacaan/pembangkitan koordinat titik: `ee.FeatureCollection.randomPoints` dengan `seed=42` sebanyak 500 titik (`Untitled3.ipynb` sel 1) dan 300 titik (`Untitled3.ipynb` sel 3).
- Pengambilan citra Sentinel-2: `COPERNICUS/S2_SR_HARMONIZED` yang dibatasi oleh `lombok_tengah` dan diwilayahi dengan `mask_awan` berbasis `SCL` (kelas 3, 8, 9, 10, 11 disingkirkan).
- Perhitungan NDVI: `tambah_ndvi` dengan `normalizedDifference(['B8', 'B4'])`.
- Ekstraksi pada titik: komposit median per musim/bulan dilanjutkan `reduceRegion` (`mean`, `max`, `min`, skala 10 m) pada geometri titik, dengan kolom `vh_mean`, `vv_mean`, `hujan_total`, `hari_kering`, dan `elevasi`.
- Penyimpanan hasil: kedua notebook mencetak konfirmasi penyimpanan (`fitur_musiman_titik_2021_2025.csv` dan `fitur_bulanan_2021_2025_revisi.csv`), dan kedua berkas hadir di workspace dengan 2.500×19 serta 18.000×16 baris/kolom. Pada tingkat kabupaten, `Untitled2.ipynb` sel 9–10 juga menghasilkan `hasil_gee/ndvi_s2_bulanan.csv` (5×2).

**B. Kelayakan NDVI sebagai fitur penelitian — BELUM TERVALIDASI.** Keberhasilan teknis di atas **tidak** serta-merta membuktikan bahwa nilai NDVI layak dipakai sebagai prediktor pertumbuhan padi. Berdasarkan pemeriksaan data aktual:
- **Missing value:** 1.729 dari 18.000 baris bulanan (9,61%) memiliki `ndvi_mean/max/min = NaN`; pada agregasi kabupaten, `2026-02` bernilai `NaN` karena seluruh 6 citra Februari tertutup awan 98,2–100% (`Untitled2.ipynb` sel 11). `fitur_musiman_titik_2021_2025.csv` tidak memiliki `NaN` pada kolom NDVI.
- **Konsistensi spasial/statistik:** `ndvi_mean = ndvi_max = ndvi_min` pada seluruh 2.500 baris musiman dan 90,4% baris bulanan, menandakan sampel satu piksel 10 m, bukan luas lahan; perbaikan berupa penyangga `BUFFER_M = 20` m dan `n_obs_ndvi` baru dirancang pada `pipeline_label_proksi_padi.ipynb` sel 7–8 dan belum dieksekusi.
- **Kewajaran rentang nilai:** `fitur_bulanan_2021_2025_revisi.csv` memiliki NDVI minimum `-1,0` dan maksimum `0,95745` (rata-rata `0,5374`); `fitur_musiman_titik_2021_2025.csv` berkisar `-0,57476` hingga `0,90183` (rata-rata `0,5610`). Nilai negatif, termasuk batas bawah teoretis `-1,0`, memerlukan pemeriksaan outlier/artifact masker awan dan atmosfer sebelum digunakan.
- **Kesesuaian fase tanam:** dataset bulanan mencakup seluruh 12 bulan kalender (termasuk musim kemarau) tanpa penanda fase pertumbuhan padi; dataset musiman mengagregasi Nov–Apr menjadi satu nilai tunggal sehingga tidak memisahkan fase vegetatif, generatif, dan panen. Belum ada evaluasi keselarasan waktu pengamatan dengan fenologi padi.
- **Kualitas citra & kelengkapan temporal:** tidak tersedia catatan jumlah pengamatan valid per titik/bulan (`n_obs_ndvi`) pada dataset yang sudah ada, tidak ada uji kelengkapan deret waktu per titik, dan belum ada analisis sensitivitas terhadap tutupan awan selain pemeriksaan Februari 2026 di `Untitled2.ipynb` sel 11.
- **Kesesuaian lokasi:** titik pada `Untitled3.ipynb` tidak dibatasi ke lahan sawah (elevasi hingga 2.261–2.384 m), sehingga nilai NDVI dapat berasal dari tutupan lahan non-padi.

Dengan demikian, status yang dapat dinyatakan saat ini adalah: **ekstraksi NDVI per titik berhasil secara teknis, tetapi kelayakannya sebagai fitur penelitian masih memerlukan validasi lebih lanjut** (pemeriksaan missing value dan outlier, konsistensi temporal, keselarasan fase tanam, kualitas awan, serta kurasi titik sawah).

## 6. Struktur Folder dan File

```text
eart-citra/
├── README.md, TODO.md, requirements.txt, .env.example, .gitignore
├── data/
│   ├── raw/
│   │   └── data_sawah_lombok.csv              # 100 koordinat, NDVI 100% NaN (asal belum terverifikasi)
│   ├── interim/
│   │   ├── titik_sawah_mentah.csv             # 600 titik kandidat sawah
│   │   ├── s1_vh_vv_lombok_tengah.csv         # Deret S1 descending (identik dengan hasil_gee)
│   │   └── hasil_gee/                         # 10 CSV agregasi kabupaten
│   │       ├── chirps_harian.csv
│   │       ├── chirps_mingguan.csv
│   │       ├── gabungan_ndvi_s1_bulanan.csv
│   │       ├── ndvi_s2_bulanan.csv
│   │       ├── s1_ascending_jumlah_per_bulan.csv
│   │       ├── s1_bulanan_descending.csv
│   │       ├── s1_descending_jumlah_per_bulan.csv
│   │       ├── s1_vh_vv_per_tanggal.csv
│   │       ├── s1_vh_vv_per_tanggal_ascending.csv
│   │       └── uji_hujan_vh.csv
│   └── processed/
│       ├── fitur_bulanan_2021_2025_revisi.csv # 18.000 × 16 fitur bulanan per titik
│       └── fitur_musiman_titik_2021_2025.csv  # 2.500 × 19 fitur musiman per titik
├── notebooks/
│   ├── 01_sentinel2_ndii_exploration.ipynb       # ← Untitled.ipynb
│   ├── 02_regional_multisensor_timeseries.ipynb  # ← Untitled2.ipynb
│   ├── 03_spatiotemporal_feature_extraction.ipynb# ← Untitled3.ipynb
│   └── 04_proxy_label_pipeline.ipynb             # ← pipeline_label_proksi_padi.ipynb
├── src/
│   ├── data/{__init__.py,load_data.py}           # Registry & pemuat dataset kanonik
│   ├── preprocessing/{__init__.py,spatial_validation.py}
│   ├── features/{__init__.py,ndvi_extraction.py} # NDVI buffer 20 m + audit kualitas
│   ├── labeling/{__init__.py,proxy_label.py}     # Ambang baseline & fungsi label (deferred)
│   └── utils/{paths.py,validation.py}            # Path kanonik, checksum, scanner, audit
├── outputs/{figures/,tables/,maps/}
│   └── tables/audit_*.csv                        # 6 tabel audit lokal
├── docs/{data_dictionary.md,methodology.md}
└── .git/
```

`Untitled1.ipynb`, 5 checkpoint `.ipynb`, dan 3 checkpoint CSV duplikat dihapus setelah persetujuan pengguna. Seluruh path CSV di keempat notebook kini memakai konstanta dari `src/utils/paths.py`; modul GEE di `src/` memuat `ee` secara *lazy* sehingga audit lokal tetap berjalan tanpa `earthengine-api`, `geemap`, maupun `geopandas`. Belum ada direktori model hasil pelatihan.

## 7. Teknologi dan Library

Bahasa pemrograman: **Python** (metadata kernel notebook mencatat Python `3.14.3`, `ipykernel`).

Library eksternal yang benar-benar diimpor di notebook:

| Library | Nama paket | Digunakan untuk | Notebook |
|---|---|---|---|
| `ee` | `earthengine-api` | Akses Google Earth Engine, ekstraksi citra & ekspor | Semua notebook |
| `geemap` | `geemap` | Visualisasi peta interaktif | `Untitled2.ipynb`, `Untitled3.ipynb` |
| `geopandas` | `geopandas` | *Spatial join* titik dengan batas kecamatan (rancangan) | `pipeline_label_proksi_padi.ipynb` |
| `pandas` | `pandas` | Tabel, agregasi, deret waktu, I/O CSV | `Untitled2.ipynb`, `Untitled3.ipynb`, `pipeline_label_proksi_padi.ipynb` |
| `numpy` | `numpy` | Operasi numerik & placeholder `np.nan` | `Untitled3.ipynb`, `pipeline_label_proksi_padi.ipynb` |
| `matplotlib` | `matplotlib` | Grafik NDVI, backscatter, hujan | `Untitled2.ipynb` |
| `scipy` | `scipy` | `scipy.stats.spearmanr` | `Untitled2.ipynb` |
| `dotenv` | `python-dotenv` | Membaca `GEE_PROJECT_ID` dari file `.env` | Semua notebook |

Standard library yang digunakan: `os`, `time` (tidak dicantumkan dalam `requirements.txt`).

Platform dan dataset eksternal: Google Earth Engine (GEE), Google Drive ekspor, Sentinel-1 GRD, Sentinel-2 SR/Harmonized, CHIRPS, FAO GAUL, ESA WorldCover, SRTM.

**Catatan versi:** versi paket tidak tercatat dalam notebook maupun file konfigurasi proyek. Lingkungan Python lokal yang digunakan untuk audit ini (Python 3.14.4) memiliki `pandas 3.0.2`, `numpy 2.5.5`, `matplotlib 3.11.2`, dan `scipy 1.18.1`, tetapi **tidak** memiliki `earthengine-api`, `geemap`, maupun `geopandas`; dengan demikian versi ketiga paket tersebut tidak dapat diverifikasi dan `requirements.txt` sengaja tidak mencantumkan nomor versi.

## 8. Status Proyek

**Selesai (berbukti):** delimitasi Lombok Tengah dan cropland; ekstraksi dan penyimpanan 15 CSV fitur/deret waktu Sentinel-1, Sentinel-2 NDVI, dan CHIRPS (agregat kabupaten maupun titik); tabel titik kandidat sawah (`titik_sawah_mentah.csv`); rancangan terstruktur pipeline label proksi beserta uji sensitivitas ambang (`04_proxy_label_pipeline.ipynb`); **refactoring struktur folder, 4 notebook berlabel fungsi, modul `src/`, dan 6 tabel audit kualitas lokal** dengan checksum 15 CSV identik sebelum/sesudah pemindahan.

**Belum selesai / belum terverifikasi:** validasi lapang atau visual titik sawah; *spatial join* kecamatan (gagal karena shapefile tidak ada); ekspor NDII S2 (gagal karena cakupan autentikasi); ekstraksi 9 musim S1 *ascending* (gagal karena batas konkurensi GEE); eksekusi ulang GEE untuk NDVI buffer 20 m + `n_obs_ndvi` (modul siap, belum dijalankan sesuai keputusan pengguna); integrasi ENSO/IOD; perhitungan label proksi pada data asli (**ditunda** sampai titik sawah dan NDVI diperbaiki, ambang baseline tidak diubah); pemeriksaan distribusi dan kualitas label; penyatuan menjadi dataset ML final; pelatihan, evaluasi, validasi lintas musim, analisis faktor, dan peta risiko.

## 9. Instalasi dan Cara Menjalankan

1. Siapkan lingkungan Python 3 (notebook disusun pada Python 3.14.3) dan instal seluruh dependensi dari `requirements.txt`:

   ```bash
   pip install -r requirements.txt
   ```

2. Buat file `.env` di root workspace berdasarkan template `.env.example`, lalu isi dengan Project ID Google Cloud yang terhubung ke Google Earth Engine:

   ```bash
   cp .env.example .env
   ```

   Isi `.env` (file ini masuk `.gitignore` dan **tidak boleh di-commit**):

   ```text
   GEE_PROJECT_ID=<project-id-google-cloud-anda>
   ```

   Seluruh notebook memuat variabel tersebut melalui `load_dotenv()` dan memanggil `ee.Initialize(project=os.environ["GEE_PROJECT_ID"])`; tidak ada lagi Project ID yang ditulis langsung di source code atau output notebook.

3. Autentikasi Google Earth Engine:

   ```python
   import os
   from dotenv import load_dotenv
   import ee

   load_dotenv()
   ee.Authenticate()
   ee.Initialize(project=os.environ["GEE_PROJECT_ID"])
   ```

   Untuk ekspor ke Google Drive diperlukan cakupan OAuth Drive; kegagalan `insufficient authentication scopes` yang tersimpan pada output error `Untitled.ipynb` dan `Untitled1.ipynb` menunjukkan token lama belum mencakup izin tersebut. Semua output autentikasi (termasuk URL otorisasi, kode verifikasi OAuth, dan pesan penyimpanan token) telah dibersihkan dari notebook. Apabila menjalankan `ee.Authenticate()` kembali, **hapus output sel autentikasi sebelum menyimpan atau membagikan notebook**.

4. Jalankan notebook di `notebooks/` dari root proyek (bootstrap menambahkan root ke `sys.path` dan mengimpor konstanta `src.utils.paths`):
   - `02_regional_multisensor_timeseries.ipynb` — prasyarat `titik`/`lombok_tengah`, menghasilkan seluruh CSV di `data/interim/hasil_gee/` dan `data/interim/s1_vh_vv_lombok_tengah.csv`.
   - `03_spatiotemporal_feature_extraction.ipynb` — sel 1 menghasilkan `data/processed/fitur_musiman_titik_2021_2025.csv`; sel 3 menghasilkan `data/processed/fitur_bulanan_2021_2025_revisi.csv`.
   - `04_proxy_label_pipeline.ipynb` — sel 4 menghasilkan `data/interim/titik_sawah_mentah.csv`. Sel 6 memerlukan `data/raw/batas_kecamatan_lombok_tengah.shp` yang **tidak disertakan**; sel 8 memerlukan `titik_ee` dari sel 6; sel 10 memerlukan `data/processed/fitur_bulanan_sawah_2019_2025.csv` dari sel 8. Notebook ini **belum dapat dijalankan utuh** tanpa menyiapkan shapefile dan menjalankan sel 8 terlebih dahulu.
   - `01_sentinel2_ndii_exploration.ipynb` bersifat eksploratif (NDII 2024) dan saat ini berakhir pada error autentikasi ekspor; `Untitled1.ipynb` telah dihapus.

5. Audit lokal tanpa GEE (memakai `pandas`/`numpy` yang terpasang):
   ```bash
   python -c "from src.utils.validation import audit_project; print(audit_project())"
   ```
   Modul `src/features/ndvi_extraction.py` dan `src/preprocessing/spatial_validation.py` menyediakan fungsi GEE (`ee` diimpor hanya saat fungsi dipanggil) dengan `BUFFER_M = 20` dan `enforce_limit=True` pada pengambilan titik; `src/labeling/proxy_label.py` menolak menghitung label final sampai dipanggil eksplisit dengan `confirm_inputs_ready=True`.

## 10. Keterbatasan Analisis Awal

1. **Sampel tidak terkurasi sebagai sawah:** `Untitled3.ipynb` mengambil titik acak di seluruh kabupaten tanpa menerapkan `mask_crop`, terbukti dari elevasi hingga 2.261–2.384 m pada kedua dataset fitur. Masker sawah di `pipeline_label_proksi_padi.ipynb` masih berupa perkiraan dan belum diverifikasi secara visual/seharusnya dengan peta Lahan Baku Sawah resmi.
2. **Degradasi statistik NDVI per titik:** pada `fitur_musiman_titik_2021_2025.csv`, `ndvi_mean = ndvi_max = ndvi_min` untuk seluruh 2.500 baris; pada `fitur_bulanan_2021_2025_revisi.csv` hal ini terjadi pada 90,4% baris, karena `reduceRegion` pada satu titik dengan skala 10 m hanya mencakup satu piksel. `pipeline_label_proksi_padi.ipynb` sel 7–8 mengusulkan penyangga 20 m, namun belum dijalankan.
3. **Label belum tersedia:** `label_gagal` seluruhnya `NaN` pada kedua dataset utama; definisi label proksi di `pipeline_label_proksi_padi.ipynb` belum diuji pada data asli dan perlu validasi terhadap data resmi panen tingkat kecamatan apabila tersedia.
4. **Celah citra optik:** 1.729 dari 18.000 baris bulanan (9,61%) memiliki NDVI `NaN`; Februari 2026 pada agregasi kabupaten seluruhnya tertutup awan. Interpolasi linear maksimal 2 bulan diusulkan pada sel 10 pipeline, namun dapat membiaskan identifikasi anomali bila celah beruntun.
5. **Inkonsistensi dan duplikasi data:** `titik_sawah_mentah.csv` berisi 600 titik meskipun `N_TITIK = 300`; `data_sawah_lombok.csv` memiliki kolom `NDVI` seluruh kosong dan asalnya tidak terverifikasi; `s1_vh_vv_lombok_tengah.csv` identik dengan `hasil_gee/s1_vh_vv_per_tanggal.csv`; koordinat `lat`/`lon` pada dataset bulanan dan musiman menunjukkan variasi presisi desimal antarperiode meskipun berasal dari 300 dan 500 titik unik (setelah pembulatan 6 desimal).
6. **Keterbatasan spasial dan waktu:** agregasi kabupaten menggunakan satu rata-rata untuk seluruh cropland sehingga tidak menangkap variasi antar-kecamatan; batas kecamatan/desa belum tersedia (`kecamatan` dan `desa` hanya placeholder); aset GEE `FAO/GAUL/2015/level2` dan `COPERNICUS/S2_SR` telah dinyatakan deprecated dalam output notebook.
7. **Keamanan dan reproduktivitas:** output autentikasi (URL otorisasi, kode verifikasi OAuth, pesan token) dan Project ID hardcoded telah dibersihkan dari pohon kerja saat ini dan kini dikonfigurasi melalui `.env` (`GEE_PROJECT_ID`); `requirements.txt`, `.env.example`, `.gitignore`, dan pemindai `src/utils/validation.py::scan_sensitive_info` sudah tersedia (0 temuan pada pohon kerja). Kredensial OAuth yang pernah tercatat pada riwayat Git `ab41ea4` atau yang masih aktif tetap memerlukan pencabutan/rotasi manual oleh pemilik akun. Beberapa sel berakhir pada error (`insufficient authentication scopes`, `NameError: data_tabel`, `Too many concurrent aggregations`, `DataSourceError: batas_kecamatan_lombok_tengah.shp`).
8. **Belum ada indikator iklim global:** ENSO dan IOD belum diintegrasikan, sehingga analisis risiko saat ini hanya mempertimbangkan curah hujan CHIRPS, backscatter radar, NDVI, dan elevasi.

## 11. Hasil Audit Kualitas Data Lokal

Tabel lengkap tersimpan di `outputs/tables/` (`audit_dataset_inventory.csv`, `audit_sawah_points.csv`, `audit_coordinate_overlap.csv`, `audit_ndvi_quality.csv`, `audit_label_readiness.csv`, `audit_checksum_baseline.csv`). Temuan utama:

| Aspek | Hasil audit | Implikasi |
|---|---|---|
| Integritas pemindahan | 15/15 CSV, multiset SHA256 identik sebelum/sesudah relokasi | Tidak ada isi dataset yang berubah |
| `data_sawah_lombok.csv` | 100 titik, `NDVI` 100% `NaN`, 25 titik di luar perkiraan bbox Lombok Tengah (0 di luar pulau Lombok), 0 duplikat | Asal-usul tetap belum terverifikasi; jangan dipakai sebagai label/fitur |
| `titik_sawah_mentah.csv` | 600 titik unik (padahal `N_TITIK = 300`), 64/600 (10,67%) di luar bbox perkiraan, 0 duplikat | Perlu pembatasan jumlah titik + verifikasi batas wilayah/visual |
| Keselarasan identitas titik | **0 koordinat irisan** antara 600 titik sawah mentah dengan 300 titik bulanan maupun 500 titik musiman | Tabel fitur existing **bukan** berasal dari `titik_sawah_mentah.csv`; jangan digabung berdasarkan koordinat tanpa ekstraksi ulang |
| NDVI bulanan | 1.729/18.000 `NaN` (9,61%); 688 nilai < 0 (min `-1,0`); 16.271/16.271 grup (100%) `mean=max=min` | Degenerasi satu piksel 10 m; wajib ekstraksi ulang dengan `BUFFER_M = 20`, `n_obs_ndvi`, dan pemeriksaan outlier |
| NDVI musiman | 2.500/2.500 grup (100%) `mean=max=min`; 98 nilai < 0; min `-0,57476`, max `0,90183` | Sama: belum representatif luas lahan sawah |
| Label proksi | `label_gagal` 0 non-`NaN` di kedua tabel; `fitur_bulanan_sawah_2019_2025.csv` dan `dataset_model_padi.csv` tidak ada | Eksekusi ditunda sesuai persetujuan; ambang `PCT_BATAS=-0,20`, `Z_BATAS=-1,0`, `MIN_MUSIM_BASE=3` dipertahankan |
