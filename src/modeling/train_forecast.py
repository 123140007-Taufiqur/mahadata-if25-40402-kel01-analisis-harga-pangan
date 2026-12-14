"""Tahap Pemodelan & Keputusan (Gold Layer): Direct Multi-Horizon H+1..H+7 dan 4 Status Siaga."""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from src.config_loader import load_config
from src.evaluation.evaluate import compute_regression_metrics
from src.ingest.load_pihps import clean_excel_to_long, validate_clean_dataframe
from src.processing.preprocess import FEATURE_COLS, KOMODITAS_UTAMA, build_temporal_features_single

REC_MAP: dict[str, str] = {
    "MERAH (SIAGA TINGGI)": "TPID/Dinas: Intervensi operasi pasar murah & distribusi pasokan antar-daerah.",
    "KUNING (WASPADA)": "Distributor/Dinas: Pengawasan ketat stok gudang & penyesuaian jadwal pasokan.",
    "BIRU (SURPLUS PANEN)": "Petani/Bulog: Penyerapan hasil panen lokal & penyimpanan stok penyangga (cold storage).",
    "HIJAU (STABIL)": "Seluruh Pemangku Kepentingan: Kondisi pasar kondusif, lanjutkan pemantauan rutin.",
}


def classify_alert(dev_ma30_pct: float, delta_pct: float, is_anomaly: int = 0) -> str:
    """Mengklasifikasikan kondisi pasar ke 4 status peringatan dini.

    Args:
        dev_ma30_pct: Persentase deviasi prediksi terhadap rata-rata bergerak 30 hari.
        delta_pct: Persentase perubahan prediksi dibanding harga aktual terakhir.
        is_anomaly: Indikator anomali statistik (`1` jika `|Z-Score| > 3`).

    Returns:
        Label status siaga (`MERAH`, `KUNING`, `BIRU`, atau `HIJAU`).
    """
    if dev_ma30_pct > 15.0 or delta_pct > 5.0 or is_anomaly == 1:
        return "MERAH (SIAGA TINGGI)"
    if dev_ma30_pct > 5.0 or delta_pct > 1.5:
        return "KUNING (WASPADA)"
    if dev_ma30_pct < -10.0:
        return "BIRU (SURPLUS PANEN)"
    return "HIJAU (STABIL)"


def build_multihorizon_pipeline(
    df_clean: pd.DataFrame,
    max_horizon: int = 7,
    split_ratio: float = 0.8,
    alpha: float = 0.5,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Menjalankan backtesting kronologis 80:20 (t+1) dan proyeksi masa depan H+1..H+N.

    Args:
        df_clean: DataFrame Silver Layer format long bersih.
        max_horizon: Horizon prediksi maksimum dalam hari kerja (default: 7).
        split_ratio: Rasio pemisahan kronologis latih/uji (default: 0.8).
        alpha: Parameter regularisasi L2 Ridge (default: 0.5).
        seed: Seed acak deterministik (default: 42).

    Returns:
        Tuple `(df_dec, df_fc, df_eval)` untuk keputusan uji t+1, proyeksi H+1..H+N, dan tabel evaluasi.
    """
    np.random.seed(seed)
    all_dec, all_fc, all_eval = [], [], []

    for kom in KOMODITAS_UTAMA:
        raw_sub = df_clean[df_clean["komoditas"] == kom]
        if len(raw_sub) < 45:
            continue
        sub = build_temporal_features_single(raw_sub)
        valid_latest = sub.dropna(subset=FEATURE_COLS + ["z_score_30d"])
        if valid_latest.empty:
            continue

        latest_row = valid_latest.iloc[-1]
        last_date = pd.to_datetime(latest_row["tanggal"])
        last_price = float(latest_row["harga"])
        last_ma30 = float(latest_row["ma_30d"])
        last_anom = int(latest_row["is_anomaly"])
        future_dates = pd.bdate_range(start=last_date + pd.Timedelta(days=1), periods=max_horizon)

        for h in range(1, max_horizon + 1):
            tmp = sub.copy()
            tmp["target"] = tmp["harga"].shift(-h)
            tmp = tmp.dropna(subset=FEATURE_COLS + ["z_score_30d", "target"]).reset_index(drop=True)
            if len(tmp) < 15:
                continue

            cutoff = max(1, int(len(tmp) * split_ratio))
            tr, te = tmp.iloc[:cutoff], tmp.iloc[cutoff:].copy()
            if te.empty:
                continue

            # StandardScaler hanya di-fit pada data latih untuk mencegah data leakage
            scaler = StandardScaler()
            X_tr = scaler.fit_transform(tr[FEATURE_COLS])
            X_te = scaler.transform(te[FEATURE_COLS])
            model = Ridge(alpha=alpha, random_state=seed).fit(X_tr, tr["target"])
            pred_te = model.predict(X_te)

            m_ridge = compute_regression_metrics(te["target"].values, pred_te)
            m_naive = compute_regression_metrics(te["target"].values, te["harga"].values)

            all_eval.append({
                "komoditas": kom,
                "horizon_hari": h,
                "n_uji": int(len(te)),
                "mae_ridge": round(m_ridge["mae"], 1),
                "rmse_ridge": round(m_ridge["rmse"], 1),
                "r2_ridge": round(m_ridge["r2"], 4),
                "mape_ridge": round(m_ridge["mape"], 2),
                "mae_naive": round(m_naive["mae"], 1),
                "rmse_naive": round(m_naive["rmse"], 1),
                "r2_naive": round(m_naive["r2"], 4),
                "mape_naive": round(m_naive["mape"], 2),
            })

            if h == 1:
                te["target_t1"] = te["target"]
                te["prediction"] = pred_te
                te["champion_model"] = "Linear Regression (L2)"
                te["delta_t1_pct"] = np.where(
                    te["harga"] > 0, np.round(((te["prediction"] - te["harga"]) / te["harga"]) * 100, 2), 0.0
                )
                te["deviasi_ma30_pct"] = np.where(
                    te["ma_30d"] > 0, np.round(((te["prediction"] - te["ma_30d"]) / te["ma_30d"]) * 100, 2), 0.0
                )
                te["level_siaga"] = [
                    classify_alert(dv, dl, an)
                    for dv, dl, an in zip(te["deviasi_ma30_pct"], te["delta_t1_pct"], te["is_anomaly"])
                ]
                te["rekomendasi_kebijakan"] = te["level_siaga"].map(REC_MAP)
                all_dec.append(te)

            # Latih ulang pada 100% data historis untuk proyeksi out-of-sample masa depan
            sc_full = StandardScaler()
            X_full = sc_full.fit_transform(tmp[FEATURE_COLS])
            mdl_full = Ridge(alpha=alpha, random_state=seed).fit(X_full, tmp["target"])
            x_now = sc_full.transform(pd.DataFrame([latest_row[FEATURE_COLS].values], columns=FEATURE_COLS))
            pred_fut = float(mdl_full.predict(x_now)[0])

            delta_pct = round(((pred_fut - last_price) / last_price) * 100, 2) if last_price > 0 else 0.0
            dev_ma30 = round(((pred_fut - last_ma30) / last_ma30) * 100, 2) if last_ma30 > 0 else 0.0
            siaga = classify_alert(dev_ma30, delta_pct, last_anom if h == 1 else 0)

            all_fc.append({
                "komoditas": kom,
                "tanggal_basis": last_date,
                "horizon_hari": h,
                "tanggal_prediksi": future_dates[h - 1],
                "harga_terakhir": round(last_price, 0),
                "ma_30d": round(last_ma30, 2),
                "prediksi_harga": round(pred_fut, 0),
                "batas_bawah_80": round(max(0.0, pred_fut - 1.28 * m_ridge["rmse"]), 0),
                "batas_atas_80": round(pred_fut + 1.28 * m_ridge["rmse"], 0),
                "rmse_horizon": round(m_ridge["rmse"], 0),
                "mape_horizon_pct": round(m_ridge["mape"], 2),
                "delta_pct": delta_pct,
                "deviasi_ma30_pct": dev_ma30,
                "level_siaga": siaga,
                "rekomendasi_kebijakan": REC_MAP[siaga],
            })

    df_dec = pd.concat(all_dec, ignore_index=True) if all_dec else pd.DataFrame()
    df_fc = pd.DataFrame(all_fc)
    df_eval = pd.DataFrame(all_eval)
    return df_dec, df_fc, df_eval


def run_cli(input_path: str | None = None, out_dir: str = "results") -> None:
    """Menjalankan pipeline end-to-end (ingesti -> praproses -> pelatihan -> simpan hasil).

    Args:
        input_path: Jalur berkas input `.xlsx` atau `.csv` (opsional; otomatis mencari dari config).
        out_dir: Direktori penyimpanan artefak keluaran.
    """
    cfg = load_config()
    p_cfg = cfg["project"]
    paths = cfg["paths"]

    chosen: Path | None = Path(input_path) if input_path else None
    if chosen is None or not chosen.exists():
        for cand in [paths["silver_csv"], *paths["raw_excel_candidates"], paths["sample_csv"]]:
            if Path(cand).exists():
                chosen = Path(cand)
                break
    if chosen is None:
        raise FileNotFoundError("Tidak ada berkas input data ditemukan. Jalankan bash scripts/get_data.sh.")

    print(f"[Pipeline] Sumber data: {chosen}")
    if chosen.suffix.lower() == ".xlsx":
        df_clean, _ = clean_excel_to_long(chosen)
    else:
        df_clean = validate_clean_dataframe(pd.read_csv(chosen), str(chosen))

    df_dec, df_fc, df_eval = build_multihorizon_pipeline(
        df_clean,
        max_horizon=int(p_cfg["max_horizon_days"]),
        split_ratio=float(p_cfg["split_ratio"]),
        alpha=float(p_cfg["ridge_alpha"]),
        seed=int(p_cfg["seed"]),
    )

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    df_dec.to_csv(out_path / "lampung_commodity_decisions.csv", index=False)
    df_fc.to_csv(out_path / "gold_forecast_7d.csv", index=False)
    df_eval.to_csv(out_path / "eval_multihorizon.csv", index=False)
    print(
        f"[Pipeline] Selesai (seed={p_cfg['seed']}): decisions={len(df_dec):,} baris, "
        f"forecast_7d={len(df_fc):,} baris, eval={len(df_eval):,} baris -> {out_path}/"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Jalankan pipeline prediksi multi-horizon harga pangan Lampung.")
    parser.add_argument("--input", default=None, help="Jalur berkas input .xlsx/.csv")
    parser.add_argument("--output-dir", default="results", help="Direktori keluaran CSV")
    args = parser.parse_args()
    run_cli(input_path=args.input, out_dir=args.output_dir)
