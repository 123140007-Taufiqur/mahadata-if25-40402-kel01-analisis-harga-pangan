"""Tahap Evaluasi: perhitungan metrik regresi, komparasi Naive Baseline, dan ringkasan benchmark."""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Menghitung MAE, RMSE, R2, dan MAPE (%) secara konsisten.

    Args:
        y_true: Array nilai harga aktual.
        y_pred: Array nilai prediksi harga.

    Returns:
        Dictionary metrik `mae`, `rmse`, `r2`, dan `mape`.
    """
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    mask = y_t > 0
    mape = float(np.mean(np.abs((y_t[mask] - y_p[mask]) / y_t[mask])) * 100) if np.any(mask) else 0.0
    return {
        "mae": float(mean_absolute_error(y_t, y_p)),
        "rmse": float(root_mean_squared_error(y_t, y_p)),
        "r2": float(r2_score(y_t, y_p)) if len(y_t) >= 2 else 0.0,
        "mape": mape,
    }


def print_evaluation_summary(results_dir: str | Path = "results") -> None:
    """Mencetak ringkasan evaluasi lintas horizon dan benchmark paralel Spark ke terminal.

    Args:
        results_dir: Direktori tempat berkas CSV hasil evaluasi disimpan.
    """
    rdir = Path(results_dir)
    eval_path = rdir / "eval_multihorizon.csv"
    bench_path = rdir / "benchmark_spark.csv"

    if eval_path.exists():
        df_ev = pd.read_csv(eval_path)
        print("=== EVALUASI MODEL MULTI-HORIZON: RIDGE (L2) VS NAIVE BASELINE ===")
        view = df_ev[df_ev["horizon_hari"].isin([1, 3, 5, 7])][
            ["komoditas", "horizon_hari", "rmse_ridge", "rmse_naive", "mape_ridge", "mape_naive", "r2_ridge"]
        ]
        print(view.to_string(index=False))
    else:
        print(f"Berkas {eval_path} belum tersedia. Jalankan scripts/run_pipeline.sh terlebih dahulu.")

    if bench_path.exists():
        df_bm = pd.read_csv(bench_path)
        print("\n=== BENCHMARK KINERJA PARALEL APACHE SPARK (1X & 10X BEBAN) ===")
        print(df_bm.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ringkasan evaluasi model & kinerja paralel Spark.")
    parser.add_argument("--results-dir", default="results", help="Direktori hasil evaluasi (default: results)")
    args = parser.parse_args()
    print_evaluation_summary(args.results_dir)
