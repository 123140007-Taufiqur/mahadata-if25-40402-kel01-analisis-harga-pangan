#!/usr/bin/env bash
set -euo pipefail

echo "[1/2] Memeriksa data sampel & lapisan Silver lokal..."
if [ -f "results/silver_komoditas.csv" ]; then
  echo "  -> Ditemukan results/silver_komoditas.csv (9.720 baris bersih 4 komoditas utama, 2017-2026)."
fi
if [ -f "data/sample/sample_pihps_wide.xlsx" ] && [ -f "data/sample/sample_pihps_lampung.csv" ]; then
  echo "  -> Ditemukan berkas sampel uji cepat di data/sample/."
else
  echo "ERROR: Berkas sampel di data/sample/ tidak ditemukan." >&2
  exit 1
fi

echo "[2/2] Informasi data mentah lengkap PIHPS Bank Indonesia:"
if [ -f "data/raw/Harga Cabai Bawang 10 Juli 2017 - 31 Oktober 2026.xlsx" ]; then
  echo "  -> Dataset mentah lengkap sudah tersedia di data/raw/."
else
  echo "  -> Dataset mentah .xlsx tidak disimpan di repo sesuai standar."
  echo "  -> Unduh dari https://www.bi.go.id/hargapangan lalu simpan ke data/raw/ (lihat data/README.md)."
  echo "  -> Pipeline tetap dapat dijalankan ulang langsung menggunakan results/silver_komoditas.csv atau data/sample/."
fi
