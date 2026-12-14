"""Tahap Pemrosesan (Silver Layer): imputasi, rekayasa 12 fitur temporal, Z-Score & EDA."""

from __future__ import annotations

import numpy as np
import pandas as pd

KOMODITAS_UTAMA: list[str] = ["Bawang Merah", "Bawang Putih", "Cabai Merah", "Cabai Rawit"]
FEATURE_COLS: list[str] = [
    "harga", "lag_1d", "lag_2d", "lag_7d", "lag_14d", "lag_30d",
    "ma_7d", "ma_30d", "volatility_30d", "roc_7d", "bulan", "hari_minggu",
]


def filter_main_commodities(
    df: pd.DataFrame, commodities: list[str] | None = None
) -> pd.DataFrame:
    """Menyaring dataset hanya pada 4 komoditas induk untuk mencegah double counting.

    Args:
        df: DataFrame bersih format long.
        commodities: Daftar komoditas target (default: 4 komoditas utama).

    Returns:
        DataFrame terfilter dan terurut kronologis per komoditas.
    """
    targets = commodities or KOMODITAS_UTAMA
    return (
        df[df["komoditas"].isin(targets)]
        .sort_values(["komoditas", "tanggal"])
        .reset_index(drop=True)
    )


def build_temporal_features_single(
    sub: pd.DataFrame, z_threshold: float = 3.0
) -> pd.DataFrame:
    """Membentuk 12 fitur deret waktu dan indikator anomali Z-Score 30 hari untuk satu komoditas.

    Args:
        sub: DataFrame satu komoditas dengan kolom `tanggal` dan `harga`.
        z_threshold: Ambang mutlak Z-Score untuk deteksi anomali (default: 3.0).

    Returns:
        DataFrame dengan 12 kolom fitur temporal, `z_score_30d`, dan `is_anomaly`.
    """
    s = sub.sort_values("tanggal").copy()
    s["lag_1d"] = s["harga"].shift(1)
    s["lag_2d"] = s["harga"].shift(2)
    s["lag_7d"] = s["harga"].shift(7)
    s["lag_14d"] = s["harga"].shift(14)
    s["lag_30d"] = s["harga"].shift(30)
    s["ma_7d"] = s["harga"].rolling(7).mean()
    s["ma_30d"] = s["harga"].rolling(30).mean()
    s["volatility_30d"] = s["harga"].rolling(30).std()
    s["roc_7d"] = np.where(s["lag_7d"] > 0, (s["harga"] - s["lag_7d"]) / s["lag_7d"], 0.0)
    s["z_score_30d"] = np.where(
        s["volatility_30d"] > 0,
        (s["harga"] - s["ma_30d"]) / s["volatility_30d"],
        0.0,
    )
    s["is_anomaly"] = (np.abs(s["z_score_30d"]) > z_threshold).astype(int)
    s["bulan"] = s["tanggal"].dt.month
    s["hari_minggu"] = s["tanggal"].dt.dayofweek + 1
    return s


def compute_eda_stats(
    df_eda: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series | None, pd.Series | None]:
    """Menghitung statistik deskriptif dan Koefisien Variasi (CV) per komoditas.

    Args:
        df_eda: DataFrame format long dengan kolom `komoditas` dan `harga`.

    Returns:
        Tuple `(stats_df, most_volatile_row, most_stable_row)`.
    """
    stats_df = (
        df_eda.groupby("komoditas", as_index=False)["harga"]
        .agg(min="min", median="median", mean="mean", max="max", std="std")
    )
    stats_df["cv_pct"] = np.where(
        (stats_df["mean"] > 0) & stats_df["std"].notna(),
        (stats_df["std"] / stats_df["mean"]) * 100,
        np.nan,
    )
    valid_cv = stats_df["cv_pct"].dropna()
    if valid_cv.empty:
        return stats_df, None, None
    return stats_df, stats_df.loc[valid_cv.idxmax()], stats_df.loc[valid_cv.idxmin()]
