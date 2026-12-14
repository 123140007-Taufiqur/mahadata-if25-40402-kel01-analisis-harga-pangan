"""Uji unit untuk tahap ingesti, validasi skema PIHPS, imputasi, dan statistik EDA."""

import io
import unittest
import numpy as np
import pandas as pd

from src.ingest.load_pihps import clean_excel_to_long
from src.processing.preprocess import compute_eda_stats, filter_main_commodities


class TestIngestAndPreprocess(unittest.TestCase):
    def test_clean_excel_sample_and_imputation(self):
        df_clean, meta = clean_excel_to_long("data/sample/sample_pihps_wide.xlsx")
        self.assertGreater(len(df_clean), 0)
        self.assertEqual(int(df_clean["harga"].isna().sum()), 0)
        self.assertTrue({"tanggal", "komoditas", "harga", "bulan", "nama_bulan"}.issubset(df_clean.columns))
        self.assertEqual(meta["null_after"], 0)

    def test_reject_invalid_excel_schema(self):
        buf = io.BytesIO()
        pd.DataFrame({"foo": [1], "bar": [2]}).to_excel(buf, index=False)
        buf.seek(0)
        with self.assertRaises(ValueError):
            clean_excel_to_long(buf)

    def test_single_day_eda_stats_safe(self):
        df_one = pd.DataFrame({
            "tanggal": pd.to_datetime(["2026-10-30", "2026-10-30"]),
            "komoditas": ["Bawang Merah", "Cabai Merah"],
            "harga": [30900.0, 62400.0],
        })
        stats_df, most_vol, most_stab = compute_eda_stats(df_one)
        self.assertEqual(len(stats_df), 2)
        self.assertIsNone(most_vol)
        self.assertIsNone(most_stab)

    def test_filter_main_commodities_excludes_subvarieties(self):
        df_mix = pd.DataFrame({
            "tanggal": pd.to_datetime(["2026-10-30", "2026-10-30"]),
            "komoditas": ["Bawang Merah", "Bawang Merah Ukuran Sedang"],
            "harga": [30900.0, 30900.0],
        })
        filtered = filter_main_commodities(df_mix)
        self.assertEqual(filtered["komoditas"].tolist(), ["Bawang Merah"])


if __name__ == "__main__":
    unittest.main()
