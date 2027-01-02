"""Unit tests for Pure-NumPy Gradient Boosted Decision Trees."""

import os
import tempfile
import unittest
import numpy as np

from regression_data import generate_nonlinear_regression_data
from regression_tree import RegressionTree
from gbdt import GradientBoostingRegressor
from evaluate_gbdt import evaluate_and_plot


class TestGBDT(unittest.TestCase):
    def test_regression_tree_fits_simple_step_function(self):
        X = np.array([[1.0], [2.0], [3.0], [8.0], [9.0], [10.0]])
        y = np.array([2.0, 2.0, 2.0, 12.0, 12.0, 12.0])
        tree = RegressionTree(max_depth=2, min_samples_split=2).fit(X, y)
        preds = tree.predict(X)
        np.testing.assert_allclose(preds, y, atol=1e-9)

    def test_gbdt_validation_errors(self):
        with self.assertRaises(ValueError):
            GradientBoostingRegressor(loss="invalid_loss")
        with self.assertRaises(ValueError):
            GradientBoostingRegressor(learning_rate=0.0)

    def test_gbdt_staged_prediction_improves_and_huber_beats_mse_on_outliers(self):
        X_tr, X_te, y_tr, y_te = generate_nonlinear_regression_data(
            n_samples=600, outlier_fraction=0.06, random_state=7
        )
        gb_mse = GradientBoostingRegressor(n_estimators=70, learning_rate=0.1, max_depth=3, loss="squared_error").fit(X_tr, y_tr)
        gb_hub = GradientBoostingRegressor(n_estimators=70, learning_rate=0.1, max_depth=3, loss="huber").fit(X_tr, y_tr)

        staged = list(gb_hub.staged_predict(X_te))
        self.assertEqual(len(staged), 70)
        rmse_start = float(np.sqrt(np.mean((y_te - staged[0]) ** 2)))
        rmse_end = float(np.sqrt(np.mean((y_te - staged[-1]) ** 2)))
        self.assertLess(rmse_end, rmse_start)

        rmse_mse = float(np.sqrt(np.mean((y_te - gb_mse.predict(X_te)) ** 2)))
        self.assertLess(rmse_end, rmse_mse)

    def test_end_to_end_plot_export(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            img_path = os.path.join(tmp_dir, "gbdt.png")
            summary = evaluate_and_plot(img_path)
            self.assertTrue(os.path.exists(img_path))
            self.assertGreater(os.path.getsize(img_path), 5000)
            self.assertGreater(summary["GBDT (Huber Loss)"]["r2"], 0.90)


if __name__ == "__main__":
    unittest.main()
