"""Tahap Ingesti (Bronze Layer): validasi dan transformasi wide-to-long data PIHPS."""

from __future__ import annotations

import numpy as np
import pandas as pd

BULAN_LABELS: dict[int, str] = {
    1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun",
    7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec",
}
REQUIRED_CLEAN_COLS: set[str] = {"tanggal", "komoditas", "harga"}


def ensure_time_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Menambahkan kolom waktu standar (`tanggal`, `bulan`, `nama_bulan`).

    Args:
        df: DataFrame yang memuat kolom `tanggal`.

    Returns:
        DataFrame dengan tipe datetime tervalidasi dan atribut bulan.
    """
    out = df.copy()
    out["tanggal"] = pd.to_datetime(out["tanggal"], errors="coerce")
    out = out.dropna(subset=["tanggal"])
    out["bulan"] = out["tanggal"].dt.month
    out["nama_bulan"] = out["bulan"].map(BULAN_LABELS)
    return out


def validate_clean_dataframe(df: pd.DataFrame, source_name: str = "dataset") -> pd.DataFrame:
    """Memvalidasi skema DataFrame format long (`tanggal`, `komoditas`, `harga`).

    Args:
        df: DataFrame masukan dalam format long.
        source_name: Label nama sumber untuk pesan galat.

    Returns:
        DataFrame terurut kronologis per komoditas dan tanggal.

    Raises:
        ValueError: Jika kolom wajib tidak lengkap.
    """
    if not REQUIRED_CLEAN_COLS.issubset(df.columns):
        missing = sorted(REQUIRED_CLEAN_COLS - set(df.columns))
        raise ValueError(
            f"Kolom wajib {sorted(REQUIRED_CLEAN_COLS)} tidak lengkap pada {source_name} (kurang: {missing})."
        )
    out = df.copy()
    out["komoditas"] = out["komoditas"].astype(str).str.strip()
    out = out[out["komoditas"].ne("") & out["komoditas"].ne("nan") & out["komoditas"].ne("None")]
    out["harga"] = pd.to_numeric(out["harga"], errors="coerce")
    out = ensure_time_columns(out)
    return out.sort_values(["komoditas", "tanggal"]).reset_index(drop=True)


def clean_excel_to_long(excel_source) -> tuple[pd.DataFrame, dict]:
    """Membaca berkas Excel wide PIHPS, mengubah ke format long, dan mengimputasi nilai kosong.

    Args:
        excel_source: Jalur berkas `.xlsx` atau objek file-like (`BytesIO`).

    Returns:
        Tuple `(df_clean, meta)` berisi DataFrame Silver bersih dan ringkasan kualitas data.

    Raises:
        ValueError: Jika skema Excel tidak sesuai standar PIHPS atau kosong setelah dibersihkan.
    """
    df_raw = pd.read_excel(excel_source, header=0)
    if df_raw.shape[1] < 3 or not {"No", "Komoditas (Rp)"}.issubset(df_raw.columns):
        raise ValueError(
            "Format berkas Excel tidak sesuai standar PIHPS: wajib memiliki minimal 3 kolom dengan header 'No' dan 'Komoditas (Rp)'."
        )

    date_cols = df_raw.columns[2:]
    df_long = df_raw.melt(
        id_vars=["No", "Komoditas (Rp)"],
        value_vars=date_cols,
        var_name="tanggal_raw",
        value_name="harga_raw",
    )
    tanggal_str = df_long["tanggal_raw"].astype(str).str.replace(" ", "", regex=False).str.strip()
    parsed = pd.to_datetime(tanggal_str, format="%d/%m/%Y", errors="coerce")
    if parsed.isna().any():
        parsed = parsed.fillna(
            pd.to_datetime(df_long.loc[parsed.isna(), "tanggal_raw"], dayfirst=True, errors="coerce")
        )
    df_long["tanggal"] = parsed

    harga_str = (
        df_long["harga_raw"]
        .astype(str)
        .str.strip()
        .replace({"-": np.nan, "": np.nan, "nan": np.nan, "None": np.nan, "<NA>": np.nan})
        .str.replace(",", "", regex=False)
    )
    df_long["harga"] = pd.to_numeric(harga_str, errors="coerce")
    df_long = df_long.rename(columns={"Komoditas (Rp)": "komoditas"})
    df_long["komoditas"] = df_long["komoditas"].astype(str).str.strip()
    df_long = (
        df_long[df_long["komoditas"].ne("") & df_long["komoditas"].ne("nan") & df_long["komoditas"].ne("None")][
            ["tanggal", "komoditas", "harga"]
        ]
        .dropna(subset=["tanggal", "komoditas"])
        .sort_values(["komoditas", "tanggal"])
        .reset_index(drop=True)
    )
    if df_long.empty:
        raise ValueError("Tidak ada baris tanggal dan komoditas valid yang dapat diekstrak dari berkas Excel.")

    null_before = int(df_long["harga"].isna().sum())
    null_pct = (null_before / len(df_long) * 100) if len(df_long) > 0 else 0.0
    df_clean = df_long.drop_duplicates(subset=["tanggal", "komoditas"], keep="last").copy()
    df_clean["harga"] = df_clean.groupby("komoditas")["harga"].transform(lambda s: s.ffill().bfill())
    df_clean = df_clean.dropna(subset=["harga"]).reset_index(drop=True)
    if df_clean.empty:
        raise ValueError("Seluruh nilai harga bernilai kosong/tidak valid setelah pembersihan.")

    df_clean = ensure_time_columns(df_clean)
    meta = {
        "total_rows": int(len(df_clean)),
        "total_days": int(df_clean["tanggal"].nunique()),
        "null_before": null_before,
        "null_after": int(df_clean["harga"].isna().sum()),
        "null_pct": float(null_pct),
        "is_precleaned": False,
        "warnings": [],
    }
    return df_clean, meta
