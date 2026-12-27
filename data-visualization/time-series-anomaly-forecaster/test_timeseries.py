"""Unit tests for Time-Series Decomposition, Anomaly Detection & Forecasting."""

import os
import tempfile
import unittest
import numpy as np

from telemetry_generator import generate_seasonal_telemetry
from decomposer import decompose_additive
from forecaster_detector import HoltWintersForecaster, detect_residual_anomalies
from run_timeseries_pipeline import run_timeseries_diagnostics


class TestTimeSeriesComponents(unittest.TestCase):
    def test_telemetry_validation_and_reproducibility(self):
        df1 = generate_seasonal_telemetry(n_days=70, period=7, n_anomalies=3, random_state=5)
        df2 = generate_seasonal_telemetry(n_days=70, period=7, n_anomalies=3, random_state=5)
        np.testing.assert_array_equal(df1["value"].to_numpy(), df2["value"].to_numpy())
        self.assertEqual(int(df1["is_anomaly"].sum()), 3)

        with self.assertRaises(ValueError):
            generate_seasonal_telemetry(n_days=14, period=7)

    def test_additive_decomposition_identity(self):
        df = generate_seasonal_telemetry(n_days=98, period=7, n_anomalies=4)
        res = decompose_additive(df["value"].to_numpy(), period=7)
        reconstructed = res.trend + res.seasonal + res.residual
        np.testing.assert_allclose(reconstructed, res.observed, atol=1e-9)
        self.assertAlmostEqual(float(np.mean(res.seasonal[:7])), 0.0, delta=1e-9)

    def test_mad_detector_achieves_high_f1(self):
        df = generate_seasonal_telemetry(n_days=140, period=7, n_anomalies=6, random_state=42)
        decomp = decompose_additive(df["value"].to_numpy(), period=7)
        flags, _ = detect_residual_anomalies(decomp.residual, z_threshold=3.5)
        truth = df["is_anomaly"].to_numpy()
        tp = int(np.sum(flags & truth))
        self.assertGreaterEqual(tp, 5)
        self.assertEqual(int(np.sum(flags & ~truth)), 0)

    def test_end_to_end_pipeline_and_chart_export(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            chart_file = os.path.join(tmp_dir, "ts_chart.png")
            metrics = run_timeseries_diagnostics(chart_file)
            self.assertTrue(os.path.exists(chart_file))
            self.assertGreater(os.path.getsize(chart_file), 5000)
            self.assertLess(metrics["hw_rmse"], metrics["naive_rmse"])
            self.assertGreaterEqual(metrics["anomaly_f1"], 0.9)


if __name__ == "__main__":
    unittest.main()
