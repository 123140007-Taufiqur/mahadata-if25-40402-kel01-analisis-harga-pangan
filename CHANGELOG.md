# Changelog

## [v1.0-final] - 2026-12-14
### Added
- Struktur repositori sesuai Standar Pengumpulan Kode M4 (`src/`, `config/`, `data/sample/`, `notebooks/`, `scripts/`, `tests/`, `results/`, `docs/`, `LICENSE`, `.gitignore`).
- Modularisasi penuh kode pipeline ke `src/ingest`, `src/processing`, `src/modeling`, `src/evaluation`, dan `src/dashboard`.
- Skrip reprodusibilitas (`scripts/get_data.sh`, `scripts/run_pipeline.sh`, `scripts/run_eval.sh`) dan uji unit (`tests/`).
- Dokumentasi lengkap `README.md` (10 bab templat), `data/README.md`, serta analisis kritis *mean reversion* & *distribution shift* lintas sumber (PIHPS vs Kementan).

## [v0.3-m3] - 2026-12-02
### Added
- Direct Multi-Horizon Forecasting (`H+1` s.d. `H+7`) beserta pita risiko 80% (`±1,28 × RMSE`) dan perbandingan *Naive Baseline*.
- Penyederhanaan dasbor Streamlit menjadi 3 tab terfokus & perbaikan lapisan Medallion.
