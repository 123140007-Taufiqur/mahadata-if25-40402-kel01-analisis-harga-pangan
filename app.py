"""Entrypoint utama Dasbor Streamlit Kelompok 01 (memanggil modul `src.dashboard.ui`)."""

from src.dashboard.ui import (
    load_all_data,
    preview_csv_safe,
    render_status_card_html,
    run_app,
)
from src.ingest.load_pihps import clean_excel_to_long as _clean_excel_to_long
from src.processing.preprocess import compute_eda_stats

__all__ = [
    "load_all_data",
    "preview_csv_safe",
    "render_status_card_html",
    "compute_eda_stats",
    "_clean_excel_to_long",
    "run_app",
]

if __name__ == "__main__":
    run_app()
