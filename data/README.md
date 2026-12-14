# Dokumentasi Data — Kelompok 01

## 1. Sumber Data Utama
- **Nama Dataset:** Tabel Harga Harian Komoditas Pangan Strategis — Provinsi Lampung (Cabai & Bawang)
- **Penyedia:** Pusat Informasi Harga Pangan Strategis (PIHPS) Nasional, Bank Indonesia
- **Tautan Resmi:** https://www.bi.go.id/hargapangan
- **Tahun Akses:** 2026 (cakupan historis **10 Juli 2017 – 30 Oktober 2026**, 2.430 hari kerja Senin–Jumat)
- **Lisensi / Izin:** Data Terbuka Publik Pemerintah (*Public Domain / Open Government Data* Bank Indonesia), bebas digunakan untuk penelitian dan edukasi non-komersial dengan atribusi sumber.
- **Data Pribadi (PII):** **Tidak ada.** Seluruh nilai adalah agregat rata-rata harga pasar tingkat provinsi sehingga selaras dengan UU No. 27 Tahun 2022 tentang Pelindungan Data Pribadi (UU PDP).

## 2. Ukuran dan Format
| Lapisan | Berkas | Dimensi | Ukuran | Keterangan |
| :--- | :--- | :--- | :--- | :--- |
| Bronze (Mentah) | `Harga Cabai Bawang 10 Juli 2017 - 31 Oktober 2026.xlsx` *(diunduh terpisah, dikecualikan di `.gitignore`)* | 10 baris × 2.432 kolom (*wide*) | 140,6 KB | Format asli PIHPS (`No`, `Komoditas (Rp)`, tanggal `DD/ MM/ YYYY`) |
| Silver (Semua Varietas) | `clean_komoditas_lampung.csv` *(dihasilkan pipeline)* | 24.300 baris × 5 kolom (*long*) | ~1,05 MB | Pasca *reshape* & imputasi *forward-fill* (0 nilai kosong) |
| Silver (4 Komoditas Utama) | `results/silver_komoditas.csv` | 9.720 baris × 5 kolom (*long*) | 367 KB | Fokus 4 komoditas induk (bebas *double counting*) |
| Sampel Uji Cepat | `data/sample/sample_pihps_lampung.csv` & `sample_pihps_wide.xlsx` | 720 baris (180 hari) & 4 × 92 kolom | 27 KB & 10 KB | Disertakan di repo agar `run_pipeline.sh` & `pytest` langsung berjalan pasca *clone* |

## 3. Skema Kolom
- **Silver Layer (`long`):**
  - `tanggal` (`DATE`, `YYYY-MM-DD`): tanggal pencatatan hari perdagangan aktif.
  - `komoditas` (`STRING`): nama komoditas (`Bawang Merah`, `Bawang Putih`, `Cabai Merah`, `Cabai Rawit`).
  - `harga` (`DOUBLE`): harga eceran rata-rata dalam Rp/kg.
  - `bulan` (`INT`, `1–12`) & `nama_bulan` (`STRING`, `Jan–Dec`): atribut musiman.
- **Gold Layer Proyeksi (`results/gold_forecast_7d.csv`):**
  - `komoditas`, `tanggal_basis`, `horizon_hari` (`1–7`), `tanggal_prediksi`, `harga_terakhir`, `ma_30d`, `prediksi_harga`, `batas_bawah_80`, `batas_atas_80`, `rmse_horizon`, `mape_horizon_pct`, `delta_pct`, `deviasi_ma30_pct`, `level_siaga`, `rekomendasi_kebijakan`.

## 4. Praproses Utama
1. **Reshape Wide-to-Long:** Mengonversi 2.430 kolom tanggal menjadi baris deret waktu terurut per komoditas (`24.300` baris).
2. **Pembersihan Format:** Menghapus spasi berlebih pada header tanggal (`"DD/ MM/ YYYY"`), mengonversi simbol `"-"` menjadi `NaN`, dan menghapus pemisah ribuan.
3. **Imputasi Nilai Hilang:** Mengisi 840 sel kosong (**3,46%**, 84 hari/komoditas saat libur/tanpa pelaporan) dengan *forward-fill* per komoditas (dan *backfill* jika di awal deret) sehingga menjadi **0 nilai kosong**.
4. **Pencegahan *Double Counting*:** Pada template PIHPS, *Bawang Merah* dan *Bawang Putih* identik 100% dengan sub-varietas tunggalnya (*Ukuran Sedang*). Pemodelan difokuskan pada 4 komoditas induk (**9.720 baris**).
5. **Deteksi Anomali:** Menandai 159 titik lonjakan ekstrem (`|Z-Score| > 3` pada jendela 30 hari) sebagai *flag* `is_anomaly` tanpa menghapusnya karena merupakan fenomena pasar nyata.

## 5. Pernyataan Data Sintetis & Audit Sumber Alternatif
- **Dataset Uji Beban 10x (Sintetis):** Untuk eksperimen skalabilitas paralel Apache Spark (`local[1]` vs `local[4]`), lapisan Silver 9.720 baris direplikasi 10 kali secara sintetis (simulasi 10 pasar, total **97.200 baris**). Data sintetis ini **hanya digunakan untuk pengukuran waktu eksekusi (`results/benchmark_spark.csv`)** dan **tidak pernah dipakai untuk melatih atau mengevaluasi model ML**.
- **Audit Sumber Alternatif (Panel Harga Kementerian Pertanian, Nov 2026):** Saat situs PIHPS mengalami *maintenance*, tim mengaudit data harian Kementerian Pertanian (1–30 Nov 2026) dan menemukan *distribution shift* signifikan—selisih harga >Rp 1.000/kg di titik sambung 30 Okt → 1 Nov (Bawang Merah −Rp 1.721, Bawang Putih −Rp 3.543, Cabai Rawit +Rp 8.281) serta beda frekuensi pencatatan (PIHPS 5 hari kerja vs Kementan 7 hari kalender). Oleh karena itu, data Kementan **tidak dicampurkan** ke data latih PIHPS demi menjaga validitas metodologis.

## 6. Cara Memperoleh Data Lengkap
1. Unduh tabel harga harian Provinsi Lampung (Bawang Merah, Bawang Putih, Cabai Merah, Cabai Rawit; rentang 10 Juli 2017 – 30 Oktober 2026) dari https://www.bi.go.id/hargapangan dalam format `.xlsx`.
2. Simpan berkas di `data/raw/Harga Cabai Bawang 10 Juli 2017 - 31 Oktober 2026.xlsx`.
3. Atau jalankan `bash scripts/get_data.sh` untuk memverifikasi data sampel bawaan yang langsung dapat dipakai menjalankan seluruh pipeline.
