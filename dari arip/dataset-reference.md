# FlareSight — Official Dataset Links & Quickstart Guide (EDA ≤2022)

Panduan ini berisi tautan resmi seluruh dataset yang dipakai dalam **FlareSight (`revisi 4`)** serta langkah cepat menjalankan skrip [`flaresight_eda_le2022.py`](file:///home/antigravity/flaresight_eda/flaresight_eda_le2022.py) secara lokal tanpa membocorkan data holdout 2023–2025.

---

## 1. Daftar Tautan Resmi Dataset

| No | Dataset | Peran di FlareSight | Tautan Resmi | Akses / Catatan |
|---|---|---|---|---|
| 1 | **VIIRS Nightfire (VNF v4.0)** — Earth Observation Group (EOG) | Input deteksi malam utama (S-NPP 2012+, NOAA-20 2018+, NOAA-21 2023+); suhu, luas sumber, radiant heat (RH) terkoreksi atenuasi uap air tropis | Portal utama: https://eogdata.mines.edu/products/vnf/<br>Spesifikasi VNF v4.0: https://eogdata.mines.edu/products/vnf/vnf_v40.html<br>Subscriber Portal: https://eogdata.mines.edu/products/vnf/subscribers/ | Unduh format harian **ezCSV** (pilih ≤2022 untuk EDA/train, 2023–2025 untuk holdout). Memerlukan registrasi akun/lisensi akademik/non-komersial EOG. |
| 2 | **EOG Multiyear VIIRS Nightfire Upstream Flaring (2012–2025)** — Zenodo | **Jalur cepat publik (tanpa tunggu lisensi)** untuk EDA katalog situs & total tahunan/bulanan Indonesia ≤2022 (`annual_flare_site_records.csv`, 27,8 MB) | https://zenodo.org/records/23091822 | Terbuka langsung (langsung klik Download `annual_flare_site_records.csv`). |
| 3 | **World Bank Global Gas Flaring Estimates** | Benchmark legacy/historis tahunan (Elvidge 2016) & cek konsistensi volume per situs | Data Catalog: https://datacatalog.worldbank.org/search/dataset/0037743<br>Profil Regulasi Indonesia: https://flaringventingregulations.worldbank.org/indonesia | Terbuka langsung (Excel/CSV). |
| 4 | **NASA LAADS DAAC VIIRS Cloud Mask (750 m L2 Swath)** | Masker observasi per titik situs (*observed-burning*, *observed-clear*, *cloudy*, *no overpass*) | • **S-NPP (`CLDMSK_L2_VIIRS_SNPP`, 2012+)**: https://doi.org/10.5067/VIIRS/CLDMSK_L2_VIIRS_SNPP.001<br>• **NOAA-20 V2 (`CLDMSK_L2_VIIRS_NOAA20`, 2018+)**: https://doi.org/10.5067/VIIRS/CLDMSK_L2_VIIRS_NOAA20.002<br>• **NOAA-21 (`CLDMSK_L2_VIIRS_NOAA21`, 2023+)**: https://doi.org/10.5067/VIIRS/CLDMSK_L2_VIIRS_NOAA21.001<br>• Registrasi gratis Earthdata Login: https://urs.earthdata.nasa.gov/ | Gratis dengan NASA Earthdata Login; akses via Python `earthaccess` (ambil hanya koordinat situs, bukan seluruh swath). |
| 5 | **OGIM (Oil and Gas Infrastructure Mapping Database)** — Omara et al. (2023) | Filter aset hulu (buang kilang/LNG/kebakaran) + **kriteria triage jarak ke jaringan pipa/fasilitas gas** | Zenodo (versi terbaru v3.1): https://zenodo.org/records/15103476/latest<br>Paper ESSD: https://doi.org/10.5194/essd-15-3761-2023 | Terbuka langsung (format GeoPackage `.gpkg` — pakai layer upstream facilities & pipelines). |
| 6 | **ESDM One Map Indonesia** | Poligon Wilayah Kerja (WK) migas Indonesia & batas onshore/offshore | https://geoportal.esdm.go.id | Portal publik Kementerian ESDM (ekspor/layer WK Migas). |
| 7 | **New Mexico Oil Conservation Division (OCD) — C-115 & C-129** | Validasi lintas-wilayah: **C-115** (total bulanan Property & variabilitas temporal) + **C-129** (laporan insiden/malfunction) | Portal Statistik: https://www.emnrd.nm.gov/ocd/ocd-data/statistics/<br>OCD Natural Gas Waste Hub: https://ocd-hub-nm-emnrd.hub.arcgis.com/ | Terbuka langsung (CSV/GIS). Ingat: C-115 bukan label routine/event; gunakan C-129 untuk verifikasi event. |
| 8 | **ORNL DAAC Global Gas Flare Survey (2012–2019)** *(opsional tambahan)* | Katalog situs historis tambahan | https://doi.org/10.3334/ORNLDAAC/1874 | Gratis dengan Earthdata Login. |

---

## 2. Cara Menjalankan Kode EDA ≤2022 di Laptop Anda

```bash
# 1. Buat environment & instal dependensi inti
pip install -r requirements.txt

# 2. (Opsional) Uji jalan cepat dengan data sintetis untuk cek instalasi
python3 flaresight_eda_le2022.py --demo-self-test --out-dir ./eda_smoke_test

# 3. Jalur Cepat SEKARANG (pakai file Zenodo annual_flare_site_records.csv):
python3 flaresight_eda_le2022.py \
  --catalog-csv ./annual_flare_site_records.csv \
  --out-dir ./eda_catalog_out

# 4. Jalur Utama VNF v4 harian (setelah unduh ezCSV <=2022 ke folder ./data_vnf):
python3 flaresight_eda_le2022.py \
  --vnf-dir ./data_vnf \
  --out-dir ./eda_output

# 5. Dengan pengayaan jarak pipa OGIM (opsional):
python3 flaresight_eda_le2022.py \
  --vnf-dir ./data_vnf \
  --ogim-path ./OGIM_v3.1.gpkg \
  --out-dir ./eda_output

# 6. Cetak template pengambilan NASA VIIRS L2 Cloud Mask via earthaccess:
python3 flaresight_eda_le2022.py --print-cloud-mask-template
```

## 3. Output yang Dihasilkan
- `eda_output/eda_summary_le2022.json`: Ringkasan eksak jumlah situs persisten, duty cycle deteksi, distribusi MW, stratifikasi Small/Medium/Large, dan perbandingan musim hujan vs kemarau (strictly ≤2022).
- `eda_output/site_catalog_le2022.csv`: Katalog koordinat situs persisten Indonesia + parameter normalisasi `log1p_rh_mean_le2022` & `log1p_rh_std_le2022` (train-only stats) + klasifikasi basin (Sumatra / East Kalimantan / Other) + jarak pipa OGIM.
- `eda_output/site_night_overpass_normalized_le2022.csv`: Deret waktu harian berdasar **local solar time** dan ternormalisasi **per clear-sky overpass**.
- `eda_output/constellation_shift_le2022.png` & `eda_output/example_site_le2022.png`: Grafik diagnostik 300 DPI siap untuk slide final atau Appendix 3 bila tim menjalankan data nyata.
- `eda_output/abstract_ready_snippet.txt`: 1 kalimat ringkas berbasis angka nyata (hanya dibuat bila dijalankan pada data VNF asli, tidak pernah untuk data sintetis).
