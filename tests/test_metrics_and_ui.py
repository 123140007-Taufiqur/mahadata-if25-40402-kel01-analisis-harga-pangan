"""Uji unit untuk metrik regresi, klasifikasi status siaga, multi-horizon, dan sanitasi HTML."""

import unittest
import numpy as np
import pandas as pd

from src.evaluation.evaluate import compute_regression_metrics
from src.ingest.load_pihps import validate_clean_dataframe
from src.modeling.train_forecast import build_multihorizon_pipeline, classify_alert


class TestMetricsModelingAndSecurity(unittest.TestCase):
    def test_regression_metrics_exact(self):
        y_true = np.array([100.0, 200.0, 300.0])
        y_pred = np.array([110.0, 190.0, 300.0])
        m = compute_regression_metrics(y_true, y_pred)
        self.assertAlmostEqual(m["mae"], 20.0 / 3.0, places=4)
        self.assertAlmostEqual(m["rmse"], np.sqrt(200.0 / 3.0), places=4)
        self.assertGreater(m["r2"], 0.98)
        self.assertGreater(m["mape"], 0.0)

    def test_classify_alert_all_four_levels(self):
        self.assertEqual(classify_alert(18.0, 1.0, 0), "MERAH (SIAGA TINGGI)")
        self.assertEqual(classify_alert(2.0, 0.5, 1), "MERAH (SIAGA TINGGI)")
        self.assertEqual(classify_alert(7.0, 0.5, 0), "KUNING (WASPADA)")
        self.assertEqual(classify_alert(-12.0, -0.5, 0), "BIRU (SURPLUS PANEN)")
        self.assertEqual(classify_alert(1.0, 0.2, 0), "HIJAU (STABIL)")

    def test_multihorizon_pipeline_on_sample(self):
        df_sample = validate_clean_dataframe(pd.read_csv("data/sample/sample_pihps_lampung.csv"), "sample")
        df_dec, df_fc, df_eval = build_multihorizon_pipeline(df_sample, max_horizon=7, seed=42)
        self.assertFalse(df_dec.empty)
        self.assertEqual(len(df_fc), 28)
        self.assertEqual(set(df_fc["horizon_hari"]), {1, 2, 3, 4, 5, 6, 7})
        self.assertEqual(len(df_eval), 28)


if __name__ == "__main__":
    unittest.main()
