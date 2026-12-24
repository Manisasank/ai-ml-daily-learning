"""Unit tests for ML Diagnostics Visualizer package."""

import os
import tempfile
import unittest
import numpy as np

from benchmark_models import create_classification_split, train_diagnostic_suite
from metrics import compute_calibration_bins, compute_classifier_diagnostics
from plotter import render_diagnostic_dashboard
from run_diagnostics import run_pipeline


class TestBenchmarkAndMetrics(unittest.TestCase):
    def test_classification_split_shapes_and_validation(self):
        x_tr, x_te, y_tr, y_te = create_classification_split(n_samples=400, test_size=0.25, random_state=7)
        self.assertEqual(len(x_tr), 300)
        self.assertEqual(len(x_te), 100)
        self.assertAlmostEqual(float(np.mean(x_tr)), 0.0, delta=1e-6)

        with self.assertRaises(ValueError):
            create_classification_split(n_samples=20)
        with self.assertRaises(ValueError):
            create_classification_split(n_samples=200, test_size=0.9)

    def test_calibration_bins_and_ece_bounds(self):
        y_true = np.array([0, 0, 1, 1, 0, 1, 1, 0])
        y_proba = np.array([0.1, 0.2, 0.8, 0.9, 0.3, 0.7, 0.85, 0.15])
        confs, accs, counts, ece = compute_calibration_bins(y_true, y_proba, n_bins=5)
        self.assertEqual(int(np.sum(counts)), len(y_true))
        self.assertGreaterEqual(ece, 0.0)
        self.assertLessEqual(ece, 1.0)
        self.assertEqual(len(confs), len(accs))

    def test_calibration_rejects_invalid_probabilities(self):
        with self.assertRaises(ValueError):
            compute_calibration_bins(np.array([0, 1]), np.array([-0.1, 0.5]))

    def test_end_to_end_pipeline_generates_png(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_png = os.path.join(tmp_dir, "dashboard.png")
            report = run_pipeline(out_png)
            self.assertTrue(os.path.exists(out_png))
            self.assertGreater(os.path.getsize(out_png), 5000)
            self.assertIn("GradientBoosting", report)
            self.assertGreater(report["GradientBoosting"]["roc_auc"], 0.85)


if __name__ == "__main__":
    unittest.main()
