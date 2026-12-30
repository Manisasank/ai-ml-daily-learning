"""Unit tests for Pure-NumPy Isolation Forest Fraud Detection."""

import unittest
import numpy as np

from transaction_generator import generate_transaction_dataset
from isolation_tree import IsolationTree, average_path_length
from isolation_forest import IsolationForest
from evaluate_fraud import compute_fraud_metrics


class TestIsolationTreeAndForest(unittest.TestCase):
    def test_average_path_length_cases(self):
        self.assertEqual(average_path_length(1), 0.0)
        self.assertEqual(average_path_length(2), 1.0)
        self.assertGreater(average_path_length(256), 9.0)

    def test_tree_isolates_extreme_outlier_earlier(self):
        rng = np.random.RandomState(11)
        data = rng.normal(0.0, 1.0, size=(200, 4))
        tree = IsolationTree(height_limit=8, random_state=11).fit(data)
        self.assertLess(tree.path_length(np.array([10.0, 10.0, 10.0, 10.0])), tree.path_length(np.zeros(4)))

    def test_iforest_validation_and_bounds(self):
        with self.assertRaises(ValueError):
            IsolationForest(contamination=0.8)
        with self.assertRaises(ValueError):
            IsolationForest(max_samples=2)

    def test_iforest_fraud_detection_auc_and_f1(self):
        X, y, _ = generate_transaction_dataset(n_normal=900, n_fraud=35, random_state=42)
        iforest = IsolationForest(
            n_estimators=100,
            max_samples=256,
            contamination=35 / 935,
            random_state=42,
        ).fit(X)
        scores = iforest.anomaly_score(X)
        preds = iforest.predict(X)
        self.assertTrue(np.all((scores > 0.0) & (scores <= 1.0)))

        metrics = compute_fraud_metrics(y, scores, preds)
        self.assertGreaterEqual(metrics["roc_auc"], 0.98)
        self.assertGreaterEqual(metrics["pr_auc"], 0.95)
        self.assertGreaterEqual(metrics["f1"], 0.90)


if __name__ == "__main__":
    unittest.main()
