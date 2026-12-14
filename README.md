# Analisis Data Besar Harga Komoditas Cabai dan Bawang di Provinsi Lampung Menggunakan Apache Spark

Tugas Besar Mahadata (IF25-40402) — Program Studi Teknik Informatika, Institut Teknologi Sumatera.  
Kelompok 01 — Dosen pengampu: Meida Cahyo Untoro, S.Kom., M.Kom.

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://mahadata-kelompok-01-a8ekqysds2wqtmqynghcn7.streamlit.app)

- **Live Demo Dasbor:** https://mahadata-kelompok-01-a8ekqysds2wqtmqynghcn7.streamlit.app
- **Video Demonstrasi (YouTube):** https://youtu.be/oDJq4n8vgvg?si=EnYkOchFr8wvQVSH

## 1. Ringkasan

Harga harian komoditas hortikultura strategis di Provinsi Lampung (Cabai Merah, Cabai Rawit, Bawang Merah, dan Bawang Putih) mengalami fluktuasi tajam sepanjang 2017–2026 dengan Koefisien Variasi (CV) tertinggi pada Cabai Merah (**37,61%**, rentang Rp 16.900–Rp 104.100/kg) dan Cabai Rawit (**35,59%**), disertai **159 titik anomali** (`|Z-Score| > 3`). Proyek ini membangun *pipeline* analitik *end-to-end* berbasis **Apache Spark (PySpark & Spark MLlib)** dengan **Arsitektur Medallion (Bronze → Silver → Gold)** pada 24.300 rekaman harian PIHPS Bank Indonesia (difokuskan pada **9.720 baris bersih** 4 komoditas induk, 0 nilai kosong pasca imputasi *forward-fill*). Pemodelan regresi terdistribusi pada *chronological split* 80:20 menunjukkan **Linear Regression (L2)** mengungguli Random Forest dan GBTRegressor pada horizon `t+1` ($R^2$ **0,9398–0,9789**, MAPE **0,72%–3,35%**) serta menekan RMSE lebih rendah daripada *Naive Baseline* pada perluasan **Direct Multi-Horizon (`H+5` s.d. `H+7`)** untuk tiga komoditas volatil. Uji skalabilitas paralel Spark mencapai *speedup* **1,82x** pada beban 1x (9.720 baris) dan meningkat ke **3,08x** pada beban 10x sintetis (97.200 baris), dengan keluaran disajikan melalui dasbor interaktif **Streamlit 3 tab** lengkap dengan pita risiko 80% dan 4 Status Siaga.

## 2. Anggota dan Peran

| Nama | NIM | Peran | Akun Git |
|------|-----|-------|----------|
| Taufiqur Rahman | 123140007 | Koordinator, Dasbor Streamlit, Deployment & Etika | [@123140007-Taufiqur](https://github.com/123140007-Taufiqur) |
| Rizky Patriawan | 123140112 | Data Pipeline Engineer & Arsitektur Medallion (Spark) | [@Rizky-Patriawan](https://github.com/Rizky-Patriawan) |
| Ilyas Ramadhan | 123140016 | Analis Data, Pemodelan MLlib (Multi-Horizon) & Kinerja | [@03ilyas](https://github.com/03ilyas) |
| Ahmad Mulia Saputra | 123140168 | Integrasi Penyimpanan, Pengujian Kualitas & CI/CD | [@Mulocoolbot](https://github.com/Mulocoolbot) |

## 3. Arsitektur Pipeline

![Arsitektur Pipeline Medallion Kelompok 01](docs/arsitektur.png)

*Pipeline* mengadopsi pemisahan **pemrosesan batch terdistribusi** (Apache Spark pada Google Colab) dan **lapisan penyajian ringan** (Streamlit Community Cloud). Berkas Excel mentah PIHPS (*Bronze*) diubah ke format *long* bersih bebas nilai kosong (*Silver*), kemudian diproses melalui *Window API* untuk mengekstrak 12 fitur temporal, anomali Z-Score, pemodelan Spark MLlib `t+1` serta *Direct Multi-Horizon* `H+1`–`H+7` (*Gold*). Hasil *Gold Layer* disimpan sebagai tabel kolumnar (Parquet/CSV) sehingga dasbor web tetap responsif (<1 GB RAM) sambil tetap mendukung unggah berkas `.xlsx` baru secara *live*.

| Tahap | Teknologi | Berkas utama |
|-------|-----------|--------------|
| Ingesti | Python (Pandas, OpenPyXL) + PySpark | `src/ingest/load_pihps.py` |
| Penyimpanan | Apache Parquet & CSV (Arsitektur Medallion, CP pada CAP) | `config/pipeline_config.yaml`, `data/README.md` |
| Pemrosesan | Apache Spark (DataFrame & Window API) | `src/processing/preprocess.py`, `notebooks/EDA_Kelompok01.ipynb` |
| Analitik dan ML | Spark MLlib (LR L2, RF, GBT) + Scikit-Learn Ridge | `src/modeling/train_forecast.py`, `src/modeling/spark_pipeline.py`, `src/evaluation/evaluate.py` |
| Visualisasi | Streamlit Community Cloud + Plotly + GitHub CI/CD | `app.py`, `src/dashboard/ui.py`, `.github/workflows/release.yml` |

## 4. Data

- **Sumber:** Pusat Informasi Harga Pangan Strategis (PIHPS) Nasional — Bank Indonesia (diakses 2026), https://www.bi.go.id/hargapangan
- **Lisensi atau izin:** Data Terbuka Publik Pemerintah (*Public Domain / Open Government Data* Bank Indonesia), bebas untuk penelitian dan pemantauan inflasi non-komersial dengan atribusi sumber.
- **Ukuran dan format:** Berkas mentah `.xlsx` *wide* (10 varietas × 2.432 kolom; 140,6 KB; periode 10 Juli 2017 – 30 Oktober 2026 / 2.430 hari kerja). Pasca *reshape* menjadi 24.300 baris (*long*), dan difokuskan ke 4 komoditas induk (**9.720 baris bersih**, 0 nilai kosong) untuk pemodelan. Replikasi sintetis **10x (97.200 baris)** hanya dipakai untuk benchmark paralel Spark (rincian lengkap di `data/README.md`).
- **Cara memperoleh data:** Jalankan `bash scripts/get_data.sh` untuk memverifikasi sampel uji cepat di `data/sample/` (`sample_pihps_lampung.csv` & `sample_pihps_wide.xlsx`) atau unduh berkas `.xlsx` penuh dari situs PIHPS Bank Indonesia dan simpan di `data/raw/`.
- **Data pribadi:** **Tidak ada.** Seluruh rekaman merupakan agregat harga pasar tingkat provinsi tanpa informasi identitas pribadi (PII).

## 5. Lingkungan dan Versi

| Komponen | Versi |
|----------|-------|
| Sistem operasi | macOS / Linux (Ubuntu 22.04 LTS di GitHub Actions & Google Colab) |
| Python | 3.12 (teruji pula di 3.10+) |
| Apache Spark | 3.5.x / 4.0.5 (PySpark & Spark MLlib di Google Colab) |
| Pustaka lain | lihat `requirements.txt` (Streamlit 1.50.0, Pandas 2.2.3, Scikit-Learn 1.5.2, Plotly 5.24.1, PyArrow 18.1.0, PyYAML 6.0.2, Pytest 8.3.4) |

## 6. Cara Menjalankan Ulang

```bash
# 1. Klon repositori
git clone https://github.com/123140007-Taufiqur/mahadata-if25-40402-kel01-analisis-harga-pangan.git
cd mahadata-if25-40402-kel01-analisis-harga-pangan

# 2. Siapkan lingkungan
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 3. Ambil atau siapkan data
bash scripts/get_data.sh

# 4. Jalankan pipeline (ingesti -> praproses -> pemodelan H+1..H+7)
bash scripts/run_pipeline.sh

# 5. Jalankan evaluasi & uji unit
bash scripts/run_eval.sh

# 6. Jalankan dasbor interaktif secara lokal
streamlit run app.py
```

**Keluaran yang diharapkan & perkiraan waktu:** `run_pipeline.sh` selesai dalam **±2–5 detik** dan memperbarui berkas hasil (`lampung_commodity_decisions.csv`, `gold_forecast_7d.csv`, `eval_multihorizon.csv`) di folder `results/`. `run_eval.sh` selesai dalam **±2 detik**, menampilkan tabel evaluasi lintas horizon serta benchmark Spark, dan meluluskan seluruh uji di `tests/`. **Seed acak yang dipakai: `42`** (tercatat di `config/pipeline_config.yaml`).

## 7. Hasil Utama

| Model atau konfigurasi | Metrik 1 (RMSE Uji) | Metrik 2 (MAPE / Speedup) | Waktu (detik) |
|------------------------|---------------------|---------------------------|---------------|
| Naive Baseline (`H+5`, Bawang Merah / Cabai Merah) | Rp 2.823 / Rp 6.594 | MAPE 4,91% / 9,78% | < 0,1 |
| **Linear Regression L2 (`H+5`, Bawang Merah / Cabai Merah)** | **Rp 2.608 / Rp 6.429** | **MAPE 4,57% / 9,69%** | ~1,2 |
| Spark MLlib `t+1` — Linear Regression L2 (4 komoditas) | Rp 532 – Rp 2.638 | MAPE 0,72% – 3,35% ($R^2$ 0,94–0,98) | ~4,82 (1-core) |
| Spark Paralel 1x (`local[4]`, 4 partisi, 9.720 baris) | — | Speedup **1,82x** | 2,65 |
| Spark Paralel 10x (`local[4]`, 8 partisi, 97.200 baris) | — | Speedup **3,08x** (vs 18,90 dtk 1-core) | 6,14 |

Hasil lengkap, visualisasi, analisis kritis **bias *mean reversion*** pada harga tinggi akhir 2026, serta audit ***distribution shift* data Kementan vs PIHPS**: lihat laporan akhir (`docs/laporan-akhir.pdf`) dan slide (`docs/presentasi-akhir-kel01.pptx`).

## 8. Struktur Repositori

```text
.
├── README.md
├── LICENSE
├── CHANGELOG.md
├── requirements.txt
├── .gitignore
├── app.py                     # Entrypoint Streamlit Cloud (memanggil src/dashboard/ui.py)
├── .github/workflows/         # Otomasi CI/CD verifikasi kode & uji unit
├── config/                    # Konfigurasi YAML (seed=42) & contoh.env (tanpa kredensial)
├── data/
│   ├── README.md              # Asal, lisensi, skema, praproses & pernyataan data 10x sintetis
│   └── sample/                # Sampel kecil CSV & Excel untuk uji cepat
├── src/
│   ├── ingest/                # Validasi & reshape wide-to-long data PIHPS
│   ├── processing/            # Imputasi, filter 4 komoditas, 12 fitur temporal & EDA
│   ├── modeling/              # Direct Multi-Horizon Ridge L2 & modul PySpark MLlib
│   ├── evaluation/            # Metrik regresi vs Naive Baseline & ringkasan benchmark
│   └── dashboard/             # Antarmuka Streamlit 3 tab & sanitasi kartu HTML
├── notebooks/                 # Notebook Colab PySpark (keluaran sel dibersihkan)
├── scripts/                   # Skrip get_data.sh, run_pipeline.sh, run_eval.sh
├── tests/                     # Uji unit pembersihan data, metrik, status siaga, & pipeline
├── results/                   # Tabel evaluasi, proyeksi 7 hari, benchmark & grafik hasil
└── docs/                      # Diagram arsitektur, slide presentasi, & laporan akhir
```

## 9. Etika, Keamanan, dan Lisensi

- **Privasi & UU PDP:** Seluruh data berasal dari publikasi agregat resmi PIHPS Bank Indonesia tanpa data personal (bebas PII), sehingga patuh terhadap **UU No. 27 Tahun 2022 tentang Pelindungan Data Pribadi**. Tidak ada kata sandi, token, maupun kredensial tersimpan di repositori atau riwayat Git.
- **Potensi Bias & Keterbatasan:** (1) Imputasi *forward-fill* pada 3,46% hari tanpa pelaporan didokumentasikan terbuka; (2) fokus 4 komoditas induk mencegah *double counting*; (3) model linear menunjukkan **bias *mean reversion*** (cenderung menarik prediksi turun saat harga jauh di atas rata-rata 9 tahun sehingga gagal menangkap lonjakan musiman Desember tanpa fitur curah hujan BMKG & kalender Nataru); (4) data alternatif Kementerian Pertanian tidak dicampur karena *distribution shift* (>Rp 1.000/kg hingga +Rp 8.281/kg dan beda frekuensi 5 vs 7 hari). Oleh karena itu, 4 Status Siaga diposisikan sebagai **sistem pendukung keputusan (*decision support*)**, bukan keputusan otomatis tunggal.
- **Penggunaan Alat Bantu AI:** Sebagian proses refaktorisasi struktur kode modular, penyusunan skrip uji otomatis, dan perapian dokumentasi menggunakan bantuan alat bantu kecerdasan artifisial generatif; seluruh alur logika, verifikasi hasil, dan pengujian kode telah diperiksa serta dipahami oleh seluruh anggota Kelompok 01.
- **Lisensi Kode:** MIT License (lihat berkas `LICENSE`).

## 10. Pustaka dan Ucapan Terima Kasih

- Apache Software Foundation. (2024). *Apache Spark & MLlib documentation*. Apache License 2.0. https://spark.apache.org/docs/latest/
- Bank Indonesia. (2026). *Pusat Informasi Harga Pangan Strategis (PIHPS) Nasional: Harga harian cabai dan bawang Provinsi Lampung 2017–2026* [Data set]. https://www.bi.go.id/hargapangan
- Hyndman, R. J., & Athanasopoulos, G. (2021). *Forecasting: Principles and practice* (3rd ed.). OTexts. https://otexts.com/fpp3/
- Meng, X., et al. (2016). MLlib: Machine learning in Apache Spark. *Journal of Machine Learning Research*, 17(34), 1–7.
- Republik Indonesia. (2022). *Undang-Undang Republik Indonesia Nomor 27 Tahun 2022 tentang Pelindungan Data Pribadi*.
- Streamlit Inc. (2025). *Streamlit documentation*. Apache License 2.0. https://docs.streamlit.io/
- Zaharia, M., et al. (2016). Apache Spark: A unified engine for big data processing. *Communications of the ACM*, 59(11), 56–65. https://doi.org/10.1145/2934664
