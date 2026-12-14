"""Modul Antarmuka Dasbor Streamlit (3 Tab Terfokus) — Kelompok 01."""

from __future__ import annotations

import html
import io
import os
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config_loader import load_config
from src.ingest.load_pihps import BULAN_LABELS, clean_excel_to_long, validate_clean_dataframe
from src.modeling.train_forecast import build_multihorizon_pipeline
from src.processing.preprocess import KOMODITAS_UTAMA, compute_eda_stats

BULAN_ORDER = list(BULAN_LABELS.values())

STATUS_CONFIG = {
    "MERAH (SIAGA TINGGI)": {"bg": "#fdecea", "border": "#d62728", "text": "#9e1c1c", "color": "#d62728"},
    "KUNING (WASPADA)": {"bg": "#fff8e1", "border": "#f59f00", "text": "#8a5a00", "color": "#f59f00"},
    "HIJAU (STABIL)": {"bg": "#e9f7ef", "border": "#2ca02c", "text": "#1b6e1b", "color": "#2ca02c"},
    "BIRU (SURPLUS PANEN)": {"bg": "#e8f4fd", "border": "#1f77b4", "text": "#114c75", "color": "#1f77b4"},
}

BENCHMARK_MLLIB_T1 = pd.DataFrame([
    {"Komoditas": "Bawang Merah", "Algoritma": "Linear Regression (L2) [Spark]", "MAE (Rp)": 581, "RMSE (Rp)": 943, "R2 Score": 0.9765, "MAPE (%)": 1.45},
    {"Komoditas": "Bawang Merah", "Algoritma": "Random Forest [Spark]", "MAE (Rp)": 924, "RMSE (Rp)": 1364, "R2 Score": 0.9509, "MAPE (%)": 2.27},
    {"Komoditas": "Bawang Merah", "Algoritma": "Gradient-Boosted Trees [Spark]", "MAE (Rp)": 1178, "RMSE (Rp)": 1656, "R2 Score": 0.9277, "MAPE (%)": 2.89},
    {"Komoditas": "Bawang Merah", "Algoritma": "Naive Baseline (y_t+1 = y_t)", "MAE (Rp)": 568, "RMSE (Rp)": 981, "R2 Score": 0.9746, "MAPE (%)": 1.42},
    {"Komoditas": "Bawang Putih", "Algoritma": "Linear Regression (L2) [Spark]", "MAE (Rp)": 274, "RMSE (Rp)": 532, "R2 Score": 0.9789, "MAPE (%)": 0.72},
    {"Komoditas": "Bawang Putih", "Algoritma": "Random Forest [Spark]", "MAE (Rp)": 792, "RMSE (Rp)": 1219, "R2 Score": 0.8891, "MAPE (%)": 2.03},
    {"Komoditas": "Bawang Putih", "Algoritma": "Gradient-Boosted Trees [Spark]", "MAE (Rp)": 843, "RMSE (Rp)": 1342, "R2 Score": 0.8656, "MAPE (%)": 2.14},
    {"Komoditas": "Bawang Putih", "Algoritma": "Naive Baseline (y_t+1 = y_t)", "MAE (Rp)": 237, "RMSE (Rp)": 518, "R2 Score": 0.9800, "MAPE (%)": 0.62},
    {"Komoditas": "Cabai Merah", "Algoritma": "Linear Regression (L2) [Spark]", "MAE (Rp)": 1626, "RMSE (Rp)": 2638, "R2 Score": 0.9398, "MAPE (%)": 3.35},
    {"Komoditas": "Cabai Merah", "Algoritma": "Random Forest [Spark]", "MAE (Rp)": 2097, "RMSE (Rp)": 3228, "R2 Score": 0.9099, "MAPE (%)": 4.21},
    {"Komoditas": "Cabai Merah", "Algoritma": "Gradient-Boosted Trees [Spark]", "MAE (Rp)": 2226, "RMSE (Rp)": 3387, "R2 Score": 0.9008, "MAPE (%)": 4.46},
    {"Komoditas": "Cabai Merah", "Algoritma": "Naive Baseline (y_t+1 = y_t)", "MAE (Rp)": 1603, "RMSE (Rp)": 2655, "R2 Score": 0.9391, "MAPE (%)": 3.30},
    {"Komoditas": "Cabai Rawit", "Algoritma": "Linear Regression (L2) [Spark]", "MAE (Rp)": 1307, "RMSE (Rp)": 1931, "R2 Score": 0.9768, "MAPE (%)": 2.45},
    {"Komoditas": "Cabai Rawit", "Algoritma": "Random Forest [Spark]", "MAE (Rp)": 1822, "RMSE (Rp)": 2529, "R2 Score": 0.9603, "MAPE (%)": 3.33},
    {"Komoditas": "Cabai Rawit", "Algoritma": "Gradient-Boosted Trees [Spark]", "MAE (Rp)": 1815, "RMSE (Rp)": 2556, "R2 Score": 0.9594, "MAPE (%)": 3.29},
    {"Komoditas": "Cabai Rawit", "Algoritma": "Naive Baseline (y_t+1 = y_t)", "MAE (Rp)": 1298, "RMSE (Rp)": 1989, "R2 Score": 0.9754, "MAPE (%)": 2.45},
])


def _fmt_num(val, fmt: str, prefix: str = "", suffix: str = "") -> str:
    """Memformat angka secara aman terhadap nilai NaN/None."""
    if val is None or pd.isna(val):
        return "-"
    try:
        return f"{prefix}{format(float(val), fmt)}{suffix}"
    except (TypeError, ValueError):
        return "-"


def render_status_card_html(kom: str, row: pd.Series | dict, horizon_label: str = "H+1") -> str:
    """Merender kartu status peringatan dini HTML dengan sanitasi XSS."""
    status = str(row.get("level_siaga", "HIJAU (STABIL)"))
    cfg = STATUS_CONFIG.get(status, STATUS_CONFIG["HIJAU (STABIL)"])
    kom_safe = html.escape(str(kom))
    status_safe = html.escape(status)
    hl_safe = html.escape(str(horizon_label))
    harga_val = row.get("harga_terakhir", row.get("harga"))
    pred_val = row.get("prediksi_harga", row.get("prediction"))
    delta_val = row.get("delta_pct", row.get("delta_t1_pct"))
    dev_val = row.get("deviasi_ma30_pct")

    return (
        f'<div style="background-color:{cfg["bg"]}; border-left:5px solid {cfg["border"]}; '
        f'padding:14px 16px; border-radius:8px; margin-bottom:8px;">'
        f'<div style="font-weight:700; font-size:15px; color:#111;">{kom_safe}</div>'
        f'<div style="font-weight:700; font-size:12px; color:{cfg["text"]}; margin:3px 0 8px 0;">{status_safe}</div>'
        f'<div style="font-size:13px; color:#222; line-height:1.55;">'
        f'Aktual: <b>{_fmt_num(harga_val, ",.0f", prefix="Rp ")}</b><br>'
        f'Proyeksi {hl_safe}: <b>{_fmt_num(pred_val, ",.0f", prefix="Rp ")}</b> ({_fmt_num(delta_val, "+.2f", suffix="%")})<br>'
        f'Deviasi MA-30: <b>{_fmt_num(dev_val, "+.2f", suffix="%")}</b>'
        f'</div></div>'
    )


def preview_csv_safe(path: str, max_rows: int = 20, max_cols: int = 20) -> tuple[pd.DataFrame | None, str | None]:
    """Membaca pratinjau berkas CSV dengan batas baris/kolom agar aman untuk peramban."""
    try:
        df = pd.read_csv(path)
    except Exception as exc:
        return None, f"Gagal membaca berkas `{path}`: {exc}"
    if df.shape[1] > max_cols:
        cols = list(df.columns[:8]) + list(df.columns[-4:])
        return df[cols].head(max_rows), f"Menampilkan 12 dari {df.shape[1]:,} kolom."
    return df.head(max_rows), None


def _first_existing(paths: list[str]) -> str | None:
    for p in paths:
        if os.path.exists(p):
            return p
    return None


@st.cache_data(show_spinner="Memuat data & menghitung proyeksi harga 1–7 hari...")
def load_all_data(uploaded_bytes: bytes | None = None):
    """Memuat lapisan Silver & Gold dari `results/` atau memproses unggahan Excel secara live."""
    cfg = load_config()
    paths = cfg["paths"]

    if uploaded_bytes is not None:
        df_clean, meta = clean_excel_to_long(io.BytesIO(uploaded_bytes))
        df_dec, df_fc, df_eval = build_multihorizon_pipeline(df_clean, max_horizon=7)
        return df_clean, df_dec, df_fc, df_eval, meta, "Unggahan Excel Pengguna (Live Multi-Horizon)"

    silver_path = _first_existing([
        paths["silver_csv"],
        "data_processed/clean_komoditas_lampung.csv",
        paths["sample_csv"],
    ])
    if silver_path is not None:
        df_clean = validate_clean_dataframe(pd.read_csv(silver_path), silver_path)
        meta = {
            "total_rows": int(len(df_clean)),
            "total_days": int(df_clean["tanggal"].nunique()),
            "null_before": 0,
            "null_after": int(df_clean["harga"].isna().sum()),
            "null_pct": 0.0,
            "is_precleaned": True,
            "warnings": [],
        }
        dec_p = _first_existing([paths["decisions_csv"], "output_bigdata/lampung_commodity_decisions.csv"])
        fc_p = _first_existing([paths["forecast_csv"], "output_bigdata/gold_forecast_7d.csv"])
        ev_p = _first_existing([paths["eval_csv"], "output_bigdata/eval_multihorizon.csv"])

        df_dec = pd.read_csv(dec_p) if dec_p else None
        df_fc = pd.read_csv(fc_p) if fc_p else None
        df_eval = pd.read_csv(ev_p) if ev_p else None

        if df_dec is None or df_fc is None or df_eval is None or df_fc.empty:
            df_dec_c, df_fc_c, df_eval_c = build_multihorizon_pipeline(df_clean, max_horizon=7)
            df_dec = df_dec if df_dec is not None else df_dec_c
            df_fc = df_fc if (df_fc is not None and not df_fc.empty) else df_fc_c
            df_eval = df_eval if df_eval is not None else df_eval_c

        if "tanggal" in df_dec.columns:
            df_dec["tanggal"] = pd.to_datetime(df_dec["tanggal"], errors="coerce")
        for col_dt in ("tanggal_basis", "tanggal_prediksi"):
            if col_dt in df_fc.columns:
                df_fc[col_dt] = pd.to_datetime(df_fc[col_dt], errors="coerce")

        return df_clean, df_dec, df_fc, df_eval, meta, f"Silver & Gold Layer ({silver_path})"

    excel_p = _first_existing(paths["raw_excel_candidates"])
    if excel_p is not None:
        df_clean, meta = clean_excel_to_long(excel_p)
        df_dec, df_fc, df_eval = build_multihorizon_pipeline(df_clean, max_horizon=7)
        return df_clean, df_dec, df_fc, df_eval, meta, f"Dataset PIHPS Lokal ({os.path.basename(excel_p)})"

    return None, None, None, None, {"warnings": []}, None


def run_app() -> None:
    """Menjalankan aplikasi web Streamlit 3 tab."""
    st.set_page_config(
        page_title="Prediksi & Peringatan Dini Harga Pangan Lampung — Kelompok 01",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    cfg = load_config()
    bench_csv_path = _first_existing([cfg["paths"]["benchmark_csv"], "output_bigdata/benchmark_spark.csv"])

    with st.sidebar:
        st.title("Harga Pangan Lampung")
        st.caption("Mahadata IF25-40402 — Kelompok 01 | ITERA")
        st.divider()

        uploaded_file = st.file_uploader(
            "Unggah Dataset PIHPS Terbaru (.xlsx)",
            type=["xlsx"],
            help="Opsional: unggah berkas PIHPS terbaru untuk menghitung ulang prediksi 1–7 hari secara langsung.",
        )

        try:
            df_clean, df_dec, df_fc, df_eval, meta, source_label = load_all_data(
                uploaded_file.getvalue() if uploaded_file is not None else None
            )
        except Exception as exc:
            st.error(f"Gagal memuat dataset: {exc}")
            st.stop()

        if df_clean is None or df_clean.empty:
            st.error("Dataset PIHPS belum ditemukan. Silakan unggah berkas `.xlsx` melalui panel di atas.")
            st.stop()

        st.success(f"**Sumber Data Aktif:**\n{source_label}")
        st.caption(
            f"Periode historis: **{df_clean['tanggal'].min().strftime('%d %b %Y')}** s.d. "
            f"**{df_clean['tanggal'].max().strftime('%d %b %Y')}** ({df_clean['tanggal'].nunique():,} hari kerja)"
        )

        st.divider()
        st.markdown(
            "**Tim Kelompok 01:**\n"
            "- Taufiqur Rahman (123140007)\n"
            "- Rizky Patriawan (123140112)\n"
            "- Ilyas Ramadhan (123140016)\n"
            "- Ahmad Mulia Saputra (123140168)"
        )

    st.title("Sistem Prediksi & Peringatan Dini Harga Cabai dan Bawang")
    st.caption(
        "Provinsi Lampung (PIHPS Bank Indonesia 2017–2026) — Prediksi Multi-Horizon **1 s.d. 7 Hari Kerja ke Depan** "
        "berbasis Apache Spark MLlib & Arsitektur Medallion."
    )

    tab1, tab2, tab3 = st.tabs([
        "1. Prediksi 1–7 Hari & Status Siaga",
        "2. Evaluasi Model & Anomali",
        "3. Tren Historis & Kinerja Spark",
    ])

    # TAB 1
    with tab1:
        if df_fc is None or df_fc.empty:
            st.warning("Proyeksi multi-horizon belum tersedia untuk dataset ini.")
        else:
            ctrl1, ctrl2, ctrl3 = st.columns([2, 2, 1.5])
            tersedia_kom = [k for k in KOMODITAS_UTAMA if k in df_fc["komoditas"].unique()]
            with ctrl1:
                pilih_kom = st.selectbox(
                    "Komoditas Fokus:",
                    tersedia_kom,
                    index=tersedia_kom.index("Cabai Merah") if "Cabai Merah" in tersedia_kom else 0,
                )
            with ctrl2:
                horizon_n = st.slider(
                    "Horizon Prediksi (Hari Kerja ke Depan):",
                    min_value=1,
                    max_value=7,
                    value=5,
                    help="PIHPS mencatat hari kerja (Senin–Jumat). 5 hari kerja = 1 minggu kalender penuh.",
                )
            with ctrl3:
                window_hist = st.radio(
                    "Riwayat Grafik:", [30, 60, 90], index=1, horizontal=True, format_func=lambda x: f"{x} hari"
                )

            snap_h = df_fc[df_fc["horizon_hari"] == horizon_n].copy()
            tgl_basis_str = pd.to_datetime(snap_h["tanggal_basis"].iloc[0]).strftime("%d %b %Y")
            tgl_target_str = pd.to_datetime(snap_h["tanggal_prediksi"].iloc[0]).strftime("%d %b %Y")
            st.caption(
                f"Data aktual terakhir: **{tgl_basis_str}** → Proyeksi **H+{horizon_n}** (**{tgl_target_str}**) "
                "dengan interval ketidakpastian 80% (±1,28 × RMSE). "
                "*Catatan: saat harga jauh di atas rata-rata 9 tahun, perhatikan batas atas pita risiko 80% untuk mengantisipasi bias mean reversion.*"
            )

            cols_card = st.columns(4)
            for col, kom in zip(cols_card, KOMODITAS_UTAMA):
                m = snap_h[snap_h["komoditas"] == kom]
                with col:
                    if m.empty:
                        st.info(f"**{kom}**\nBelum tersedia.")
                    else:
                        st.markdown(render_status_card_html(kom, m.iloc[0], horizon_label=f"H+{horizon_n}"), unsafe_allow_html=True)

            hist_kom = df_clean[df_clean["komoditas"] == pilih_kom].sort_values("tanggal").tail(window_hist).copy()
            fc_kom = df_fc[(df_fc["komoditas"] == pilih_kom) & (df_fc["horizon_hari"] <= horizon_n)].sort_values("horizon_hari").copy()

            last_dt = hist_kom["tanggal"].iloc[-1]
            last_pr = float(hist_kom["harga"].iloc[-1])
            ma30_ref = float(fc_kom["ma_30d"].iloc[0])

            x_fc = [last_dt] + fc_kom["tanggal_prediksi"].tolist()
            y_fc = [last_pr] + fc_kom["prediksi_harga"].tolist()
            y_hi = [last_pr] + fc_kom["batas_atas_80"].tolist()
            y_lo = [last_pr] + fc_kom["batas_bawah_80"].tolist()

            fig_hero = go.Figure()
            fig_hero.add_trace(go.Scatter(
                x=hist_kom["tanggal"], y=hist_kom["harga"], mode="lines",
                line=dict(color="#1f77b4", width=2.2), name="Harga Aktual Historis",
            ))
            fig_hero.add_trace(go.Scatter(
                x=x_fc + x_fc[::-1], y=y_hi + y_lo[::-1], fill="toself",
                fillcolor="rgba(255, 127, 14, 0.18)", line=dict(color="rgba(255, 127, 14, 0)"),
                hoverinfo="skip", name="Rentang Risiko 80% (±1,28 RMSE)",
            ))
            fig_hero.add_trace(go.Scatter(
                x=x_fc, y=y_fc, mode="lines+markers",
                line=dict(color="#ff7f0e", width=2.6, dash="dash"), marker=dict(size=7),
                name=f"Prediksi H+1 s.d. H+{horizon_n}",
            ))
            fig_hero.add_hline(y=ma30_ref * 1.15, line_dash="dot", line_color="#d62728", annotation_text="Batas Siaga (+15% MA-30)", annotation_position="top left")
            fig_hero.add_hline(y=ma30_ref * 0.90, line_dash="dot", line_color="#1f77b4", annotation_text="Batas Surplus (-10% MA-30)", annotation_position="bottom left")
            fig_hero.update_layout(
                title=f"Proyeksi Harga {pilih_kom} — {horizon_n} Hari Kerja ke Depan ({tgl_basis_str} → {tgl_target_str})",
                xaxis_title="Tanggal", yaxis_title="Harga (Rp/kg)", hovermode="x unified",
                template="plotly_white", height=430, legend=dict(orientation="h", y=-0.18),
            )
            st.plotly_chart(fig_hero, width="stretch")

            st.subheader(f"Rincian Proyeksi Harian & Rekomendasi — {pilih_kom}")
            tbl_fc = fc_kom[[
                "horizon_hari", "tanggal_prediksi", "prediksi_harga", "batas_bawah_80",
                "batas_atas_80", "delta_pct", "deviasi_ma30_pct", "level_siaga", "rekomendasi_kebijakan",
            ]].copy()
            tbl_fc["horizon_hari"] = tbl_fc["horizon_hari"].apply(lambda h: f"H+{h}")
            tbl_fc["tanggal_prediksi"] = pd.to_datetime(tbl_fc["tanggal_prediksi"]).dt.strftime("%a, %d %b %Y")
            tbl_fc = tbl_fc.rename(columns={
                "horizon_hari": "Horizon", "tanggal_prediksi": "Tanggal Prediksi",
                "prediksi_harga": "Proyeksi (Rp)", "batas_bawah_80": "Batas Bawah 80% (Rp)",
                "batas_atas_80": "Batas Atas 80% (Rp)", "delta_pct": "Perubahan (%)",
                "deviasi_ma30_pct": "Deviasi MA-30 (%)", "level_siaga": "Status Siaga",
                "rekomendasi_kebijakan": "Rekomendasi Tindakan",
            })
            st.dataframe(
                tbl_fc.style.format({
                    "Proyeksi (Rp)": "{:,.0f}", "Batas Bawah 80% (Rp)": "{:,.0f}",
                    "Batas Atas 80% (Rp)": "{:,.0f}", "Perubahan (%)": "{:+.2f}%", "Deviasi MA-30 (%)": "{:+.2f}%",
                }),
                width="stretch", hide_index=True,
            )

            dl1, dl2 = st.columns(2)
            with dl1:
                st.download_button(
                    "Unduh Proyeksi 1–7 Hari (.csv)",
                    data=df_fc.to_csv(index=False).encode("utf-8"),
                    file_name="gold_forecast_7d.csv", mime="text/csv", width="stretch",
                )
            with dl2:
                st.download_button(
                    "Unduh Keputusan Uji t+1 (.csv)",
                    data=df_dec.to_csv(index=False).encode("utf-8"),
                    file_name="lampung_commodity_decisions.csv", mime="text/csv", width="stretch",
                )

    # TAB 2
    with tab2:
        tersedia_ev = [k for k in KOMODITAS_UTAMA if df_eval is not None and k in df_eval["komoditas"].unique()]
        pilih_kom_ev = st.selectbox("Pilih Komoditas Evaluasi:", tersedia_ev or KOMODITAS_UTAMA, key="kom_eval")

        if df_eval is not None and not df_eval.empty:
            st.subheader(f"1. Akurasi Lintas Horizon (H+1 s.d. H+7): Ridge (L2) vs Naive Baseline — {pilih_kom_ev}")
            sub_ev = df_eval[df_eval["komoditas"] == pilih_kom_ev].sort_values("horizon_hari").copy()

            c_ev1, c_ev2 = st.columns([1.3, 1.2])
            with c_ev1:
                plot_ev = pd.DataFrame({
                    "Horizon": [f"H+{h}" for h in sub_ev["horizon_hari"]] * 2,
                    "RMSE (Rp/kg)": list(sub_ev["rmse_ridge"]) + list(sub_ev["rmse_naive"]),
                    "Model": ["Linear Regression (L2)"] * len(sub_ev) + ["Naive Baseline (y_t+h = y_t)"] * len(sub_ev),
                })
                fig_ev = px.bar(
                    plot_ev, x="Horizon", y="RMSE (Rp/kg)", color="Model", barmode="group",
                    color_discrete_map={"Linear Regression (L2)": "#1f77b4", "Naive Baseline (y_t+h = y_t)": "#adb5bd"},
                    template="plotly_white",
                )
                fig_ev.update_layout(height=360, legend=dict(orientation="h", y=-0.22))
                st.plotly_chart(fig_ev, width="stretch")

            with c_ev2:
                ev_tbl = sub_ev[["horizon_hari", "rmse_ridge", "rmse_naive", "mape_ridge", "mape_naive", "r2_ridge"]].copy()
                ev_tbl["horizon_hari"] = ev_tbl["horizon_hari"].apply(lambda h: f"H+{h}")
                ev_tbl = ev_tbl.rename(columns={
                    "horizon_hari": "Horizon", "rmse_ridge": "RMSE Ridge (Rp)", "rmse_naive": "RMSE Naive (Rp)",
                    "mape_ridge": "MAPE Ridge (%)", "mape_naive": "MAPE Naive (%)", "r2_ridge": "R² Ridge",
                })
                st.dataframe(
                    ev_tbl.style.format({
                        "RMSE Ridge (Rp)": "{:,.0f}", "RMSE Naive (Rp)": "{:,.0f}",
                        "MAPE Ridge (%)": "{:.2f}%", "MAPE Naive (%)": "{:.2f}%", "R² Ridge": "{:.4f}",
                    }),
                    width="stretch", hide_index=True, height=310,
                )

        st.divider()
        st.subheader(f"2. Backtesting Periode Uji 20% (t+1) & Deteksi Anomali (|Z-Score| > 3) — {pilih_kom_ev}")
        if df_dec is not None and not df_dec.empty:
            sub_dec = df_dec[df_dec["komoditas"] == pilih_kom_ev].sort_values("tanggal")
            anom_df = sub_dec[sub_dec["is_anomaly"] == 1] if "is_anomaly" in sub_dec.columns else pd.DataFrame()

            fig_bt = go.Figure()
            if "ma_30d" in sub_dec.columns:
                fig_bt.add_trace(go.Scatter(
                    x=sub_dec["tanggal"], y=sub_dec["ma_30d"] * 1.15, mode="lines",
                    line=dict(color="rgba(214,39,40,0.5)", dash="dot", width=1.2), name="Batas Siaga (+15% MA-30)",
                ))
                fig_bt.add_trace(go.Scatter(
                    x=sub_dec["tanggal"], y=sub_dec["ma_30d"] * 0.90, mode="lines",
                    line=dict(color="rgba(31,119,180,0.4)", dash="dot", width=1.1),
                    fill="tonexty", fillcolor="rgba(160,160,160,0.10)", name="Zona Normal MA-30",
                ))
            fig_bt.add_trace(go.Scatter(x=sub_dec["tanggal"], y=sub_dec["target_t1"], mode="lines", line=dict(color="#1f77b4", width=1.8), name="Aktual (t+1)"))
            fig_bt.add_trace(go.Scatter(x=sub_dec["tanggal"], y=sub_dec["prediction"], mode="lines", line=dict(color="#ff7f0e", width=1.6, dash="dash"), name="Prediksi (t+1)"))
            if not anom_df.empty:
                fig_bt.add_trace(go.Scatter(x=anom_df["tanggal"], y=anom_df["target_t1"], mode="markers", marker=dict(color="#d62728", size=8), name=f"Anomali |Z|>3 ({len(anom_df)} titik)"))
            fig_bt.update_layout(height=400, hovermode="x unified", template="plotly_white", legend=dict(orientation="h", y=-0.2))
            st.plotly_chart(fig_bt, width="stretch")

        with st.expander("Perbandingan 3 Algoritma Spark MLlib (t+1) & Distribusi Status Siaga Periode Uji"):
            filter_kom_bench = st.multiselect("Filter Komoditas Benchmark Spark MLlib:", KOMODITAS_UTAMA, default=KOMODITAS_UTAMA)
            bench_view = BENCHMARK_MLLIB_T1[BENCHMARK_MLLIB_T1["Komoditas"].isin(filter_kom_bench)]
            if bench_view.empty:
                st.info("Pilih minimal 1 komoditas untuk menampilkan tabel benchmark.")
            else:
                st.dataframe(
                    bench_view.style.format({"MAE (Rp)": "{:,.0f}", "RMSE (Rp)": "{:,.0f}", "R2 Score": "{:.4f}", "MAPE (%)": "{:.2f}%"}),
                    width="stretch", hide_index=True,
                )

    # TAB 3
    with tab3:
        f1, f2 = st.columns([2, 1.5])
        semua_kom = sorted(df_clean["komoditas"].dropna().unique().tolist())
        with f1:
            tampilkan_semua = st.checkbox("Sertakan sub-varietas tambahan jika tersedia (default: 4 komoditas utama)", value=False)
            kom_eda_list = semua_kom if tampilkan_semua else [k for k in KOMODITAS_UTAMA if k in semua_kom]
        with f2:
            min_d, max_d = df_clean["tanggal"].min().date(), df_clean["tanggal"].max().date()
            dr = st.date_input("Rentang Tanggal Historis:", value=(min_d, max_d), min_value=min_d, max_value=max_d)
            if isinstance(dr, (tuple, list)) and len(dr) == 2:
                start_d, end_d = pd.to_datetime(dr[0]), pd.to_datetime(dr[1])
                if start_d > end_d:
                    start_d, end_d = end_d, start_d
            else:
                start_d, end_d = pd.to_datetime(min_d), pd.to_datetime(max_d)

        df_eda = df_clean[(df_clean["komoditas"].isin(kom_eda_list)) & (df_clean["tanggal"] >= start_d) & (df_clean["tanggal"] <= end_d)].copy()
        if df_eda.empty:
            st.warning("Tidak ada data pada rentang tanggal tersebut.")
        else:
            stats_df, most_vol, most_stab = compute_eda_stats(df_eda)
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Rekaman Aktif", f"{len(df_eda):,} baris", f"{df_eda['tanggal'].nunique():,} hari kerja")
            m2.metric("Nilai Kosong (Silver)", f"{int(df_eda['harga'].isna().sum())} sel", "Imputasi forward-fill")
            if most_vol is not None and most_stab is not None:
                m3.metric("Paling Volatil (CV)", str(most_vol["komoditas"]), f"CV {most_vol['cv_pct']:.2f}%", delta_color="inverse")
                m4.metric("Paling Stabil (CV)", str(most_stab["komoditas"]), f"CV {most_stab['cv_pct']:.2f}%")
            else:
                m3.metric("Paling Volatil (CV)", "N/A", "Butuh >= 2 hari")
                m4.metric("Paling Stabil (CV)", "N/A", "Butuh >= 2 hari")

            st.subheader("1. Tren Harga Historis & Pola Musiman Bulanan")
            fig_tr = px.line(df_eda, x="tanggal", y="harga", color="komoditas", template="plotly_white")
            fig_tr.update_layout(hovermode="x unified", height=360, legend=dict(orientation="h", y=-0.22))
            st.plotly_chart(fig_tr, width="stretch")

            musiman = df_eda.groupby(["bulan", "nama_bulan", "komoditas"], as_index=False)["harga"].mean().sort_values(["komoditas", "bulan"])
            fig_ms = px.line(musiman, x="nama_bulan", y="harga", color="komoditas", markers=True, category_orders={"nama_bulan": BULAN_ORDER}, template="plotly_white")
            fig_ms.update_layout(hovermode="x unified", height=320, legend=dict(orientation="h", y=-0.24))
            st.plotly_chart(fig_ms, width="stretch")

        st.divider()
        st.subheader("2. Benchmark Kinerja Paralel Apache Spark")
        if bench_csv_path and os.path.exists(bench_csv_path):
            df_bm = pd.read_csv(bench_csv_path)
            b1, b2 = st.columns([1.2, 1.3])
            with b1:
                st.dataframe(df_bm, width="stretch", hide_index=True)
            with b2:
                if {"Konfigurasi", "Waktu_Eksekusi_Detik"}.issubset(df_bm.columns):
                    fig_bm = px.bar(
                        df_bm, x="Konfigurasi", y="Waktu_Eksekusi_Detik",
                        text="Speedup" if "Speedup" in df_bm.columns else "Waktu_Eksekusi_Detik",
                        template="plotly_white",
                    )
                    fig_bm.update_traces(textposition="outside")
                    fig_bm.update_layout(height=300)
                    st.plotly_chart(fig_bm, width="stretch")

        with st.expander("Detail EDA Lanjutan: Boxplot, Korelasi Pearson & Statistik Volatilitas"):
            if not df_eda.empty:
                e1, e2 = st.columns(2)
                with e1:
                    fig_bx = px.box(df_eda, x="komoditas", y="harga", color="komoditas", template="plotly_white")
                    fig_bx.update_layout(showlegend=False, height=340, title="Distribusi & Pencilan Harga")
                    st.plotly_chart(fig_bx, width="stretch")
                with e2:
                    piv_eda = df_eda.pivot_table(index="tanggal", columns="komoditas", values="harga")
                    if piv_eda.shape[1] >= 2 and piv_eda.shape[0] >= 2:
                        fig_cr = px.imshow(piv_eda.corr().round(2), text_auto=True, color_continuous_scale="RdYlGn", zmin=-1, zmax=1, aspect="auto")
                        fig_cr.update_layout(height=340, title="Korelasi Pearson Antar-Komoditas")
                        st.plotly_chart(fig_cr, width="stretch")
                disp_st = stats_df.rename(columns={
                    "komoditas": "Komoditas", "min": "Min (Rp)", "median": "Median (Rp)",
                    "mean": "Rata-rata (Rp)", "max": "Max (Rp)", "std": "Std Dev (Rp)", "cv_pct": "CV (%)",
                }).sort_values("CV (%)", ascending=False, na_position="last")
                st.dataframe(
                    disp_st.style.format({"Min (Rp)": "{:,.0f}", "Median (Rp)": "{:,.0f}", "Rata-rata (Rp)": "{:,.0f}", "Max (Rp)": "{:,.0f}", "Std Dev (Rp)": "{:,.0f}", "CV (%)": "{:.2f}%"}, na_rep="-"),
                    width="stretch", hide_index=True,
                )
