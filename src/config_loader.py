"""Utilitas pemuatan konfigurasi pipeline dari berkas YAML (tanpa jalur absolut)."""

from pathlib import Path
from typing import Any

DEFAULT_CONFIG: dict[str, Any] = {
    "project": {
        "name": "Analisis Data Besar Harga Komoditas Cabai dan Bawang Provinsi Lampung",
        "seed": 42,
        "split_ratio": 0.8,
        "max_horizon_days": 7,
        "ridge_alpha": 0.5,
        "anomaly_z_threshold": 3.0,
    },
    "commodities": {
        "main": ["Bawang Merah", "Bawang Putih", "Cabai Merah", "Cabai Rawit"],
    },
    "alert_thresholds": {
        "red_dev_ma30_pct": 15.0,
        "red_delta_pct": 5.0,
        "yellow_dev_ma30_pct": 5.0,
        "yellow_delta_pct": 1.5,
        "blue_dev_ma30_pct": -10.0,
    },
    "paths": {
        "raw_excel_candidates": [
            "data/raw/Harga Cabai Bawang 10 Juli 2017 - 31 Oktober 2026.xlsx",
            "data/sample/sample_pihps_wide.xlsx",
        ],
        "sample_csv": "data/sample/sample_pihps_lampung.csv",
        "results_dir": "results",
        "silver_csv": "results/silver_komoditas.csv",
        "decisions_csv": "results/lampung_commodity_decisions.csv",
        "forecast_csv": "results/gold_forecast_7d.csv",
        "eval_csv": "results/eval_multihorizon.csv",
        "benchmark_csv": "results/benchmark_spark.csv",
    },
}


def load_config(config_path: str | Path = "config/pipeline_config.yaml") -> dict[str, Any]:
    """Memuat berkas konfigurasi YAML relatif terhadap root repositori.

    Args:
        config_path: Jalur relatif berkas YAML konfigurasi.

    Returns:
        Dictionary konfigurasi pipeline yang siap dipakai seluruh modul.
    """
    cfg_file = Path(config_path)
    if not cfg_file.exists():
        return DEFAULT_CONFIG.copy()
    try:
        import yaml

        loaded = yaml.safe_load(cfg_file.read_text(encoding="utf-8"))
        return loaded if isinstance(loaded, dict) else DEFAULT_CONFIG.copy()
    except ImportError:
        return DEFAULT_CONFIG.copy()
