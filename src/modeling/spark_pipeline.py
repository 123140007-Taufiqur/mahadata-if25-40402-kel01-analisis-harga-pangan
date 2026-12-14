"""Pipeline Batch Apache Spark (PySpark & Spark MLlib) untuk pemodelan & benchmark paralel."""

from __future__ import annotations

import os
import time
from pathlib import Path
import pandas as pd


def run_spark_parallel_benchmark(
    silver_csv: str | Path = "results/silver_komoditas.csv",
    output_csv: str | Path = "results/benchmark_spark.csv",
) -> pd.DataFrame:
    """Menjalankan eksperimen kinerja paralel PySpark pada skala 1x (9.720) dan 10x (97.200 baris).

    Catatan: Membutuhkan instalasi `pyspark` dan Java (JDK 11/17) pada lingkungan eksekusi.

    Args:
        silver_csv: Jalur berkas Silver Layer bersih format long.
        output_csv: Jalur berkas keluaran hasil benchmark CSV.

    Returns:
        DataFrame ringkasan waktu eksekusi dan speedup tiap konfigurasi.
    """
    from pyspark.sql import SparkSession
    from pyspark.sql import functions as F
    from pyspark.sql.window import Window

    pdf_1x = pd.read_csv(silver_csv)
    pdf_10x = pd.concat(
        [pdf_1x.assign(wilayah_sim=f"Pasar_{i:02d}") for i in range(1, 11)],
        ignore_index=True,
    )
    tmp_1x = Path("results/_tmp_bench_1x.csv")
    tmp_10x = Path("results/_tmp_bench_10x.csv")
    pdf_1x.assign(wilayah_sim="Pasar_01").to_csv(tmp_1x, index=False)
    pdf_10x.to_csv(tmp_10x, index=False)

    skenario = [
        ("Baseline 1x: local[1], 1 Partisi", "local[1]", 1, f"1x ({len(pdf_1x):,} baris)", str(tmp_1x)),
        ("Paralel 1x: local[4], 4 Partisi", "local[4]", 4, f"1x ({len(pdf_1x):,} baris)", str(tmp_1x)),
        ("Baseline 10x: local[1], 1 Partisi", "local[1]", 1, f"10x ({len(pdf_10x):,} baris)", str(tmp_10x)),
        ("Paralel 10x: local[4], 8 Partisi", "local[4]", 8, f"10x ({len(pdf_10x):,} baris)", str(tmp_10x)),
    ]

    records = []
    baselines: dict[str, float] = {}
    try:
        for lbl, master_cfg, n_part, skala, pth in skenario:
            active = SparkSession.getActiveSession()
            if active is not None:
                active.stop()
            spark = (
                SparkSession.builder.master(master_cfg)
                .appName(f"Mahadata_K01_{master_cfg}_{n_part}")
                .config("spark.sql.shuffle.partitions", str(n_part))
                .getOrCreate()
            )
            spark.sparkContext.setLogLevel("ERROR")
            spark.range(10).count()

            t0 = time.perf_counter()
            sdf = (
                spark.read.option("header", True).option("inferSchema", True).csv(pth)
                .repartition(n_part)
                .withColumn("tanggal", F.to_date("tanggal"))
                .withColumn("harga", F.col("harga").cast("double"))
                .dropna(subset=["tanggal", "komoditas", "harga"])
            )
            w = Window.partitionBy("wilayah_sim", "komoditas").orderBy("tanggal")
            sdf_out = (
                sdf.withColumn("ma_7d", F.avg("harga").over(w.rowsBetween(-6, 0)))
                .withColumn("ma_30d", F.avg("harga").over(w.rowsBetween(-29, 0)))
                .withColumn("std_30d", F.stddev("harga").over(w.rowsBetween(-29, 0)))
                .withColumn(
                    "z_score",
                    F.when(F.col("std_30d") > 0, (F.col("harga") - F.col("ma_30d")) / F.col("std_30d")).otherwise(0.0),
                )
            )
            n_rows = sdf_out.count()
            durasi = round(time.perf_counter() - t0, 2)
            spark.stop()

            if skala not in baselines:
                baselines[skala] = durasi
            sp = round(baselines[skala] / durasi, 2) if durasi > 0 else 1.0
            records.append({
                "Konfigurasi": lbl,
                "Spark_Master": master_cfg,
                "Jumlah_Partisi": n_part,
                "Skala_Data": skala,
                "Jumlah_Baris_Gold": n_rows,
                "Waktu_Eksekusi_Detik": durasi,
                "Speedup": f"{sp:.2f}x",
            })
    finally:
        for tmp_f in (tmp_1x, tmp_10x):
            if tmp_f.exists():
                os.remove(tmp_f)

    df_out = pd.DataFrame(records)
    df_out.to_csv(output_csv, index=False)
    return df_out
