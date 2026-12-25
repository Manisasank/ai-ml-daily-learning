"""Unit tests for the Collaborative Filtering & Matrix Factorization Recommender."""

import unittest
import numpy as np

from ratings_generator import generate_ratings_dataset
from user_cf import UserBasedCF
from matrix_factorization import MatrixFactorizationSVD
from evaluate_recommender import GlobalMeanBaseline, evaluate_predictions


class TestRatingsGenerator(unittest.TestCase):
    def test_determinism_and_split_disjointness(self):
        tr1, te1, titles1 = generate_ratings_dataset(n_users=30, random_state=11)
        tr2, te2, titles2 = generate_ratings_dataset(n_users=30, random_state=11)
        np.testing.assert_array_equal(tr1, tr2)
        np.testing.assert_array_equal(te1, te2)
        self.assertEqual(titles1, titles2)
        # Train and test cells must never overlap
        self.assertFalse(np.any((tr1 > 0) & (te1 > 0)))

    def test_invalid_parameters_raise(self):
        with self.assertRaises(ValueError):
            generate_ratings_dataset(n_users=2)
        with self.assertRaises(ValueError):
            generate_ratings_dataset(density=0.99)


class TestRecommenders(unittest.TestCase):
    def setUp(self):
        self.train_m, self.test_m, _ = generate_ratings_dataset(
            n_users=120, n_latent=4, density=0.32, test_ratio=0.20, random_state=42
        )

    def test_user_cf_recommends_only_unrated_items(self):
        cf = UserBasedCF(n_neighbors=10).fit(self.train_m)
        recs = cf.recommend(user_id=0, top_n=5)
        self.assertEqual(len(recs), 5)
        for item_id, score in recs:
            self.assertEqual(self.train_m[0, item_id], 0.0)
            self.assertGreaterEqual(score, 1.0)
            self.assertLessEqual(score, 5.0)

    def test_svd_converges_and_beats_user_mean_baseline(self):
        baseline = GlobalMeanBaseline().fit(self.train_m)
        svd = MatrixFactorizationSVD(
            n_factors=5, lr=0.015, reg=0.12, n_epochs=70, random_state=42
        ).fit(self.train_m)

        self.assertLess(svd.loss_history_[-1], svd.loss_history_[0])

        base_metrics = evaluate_predictions(baseline, self.test_m)
        svd_metrics = evaluate_predictions(svd, self.test_m)
        self.assertLess(svd_metrics["rmse"], base_metrics["rmse"])


if __name__ == "__main__":
    unittest.main()
