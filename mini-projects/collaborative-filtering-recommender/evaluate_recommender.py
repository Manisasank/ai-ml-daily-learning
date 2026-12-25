"""
Recommender Systems Evaluation Suite & Personalized CLI
Benchmarks Global Mean Baseline, User-Based CF, and Matrix Factorization SVD
on held-out rating RMSE, MAE, and displays personalized recommendations.
"""

from typing import Dict
import numpy as np

try:
    from .ratings_generator import generate_ratings_dataset
    from .user_cf import UserBasedCF
    from .matrix_factorization import MatrixFactorizationSVD
except ImportError:
    from ratings_generator import generate_ratings_dataset
    from user_cf import UserBasedCF
    from matrix_factorization import MatrixFactorizationSVD


class GlobalMeanBaseline:
    """Simple baseline predicting global average + user deviation."""

    def __init__(self) -> None:
        self.global_mean: float = 3.0
        self.user_means: np.ndarray = np.array([])

    def fit(self, train_matrix: np.ndarray) -> "GlobalMeanBaseline":
        observed = train_matrix > 0
        self.global_mean = float(np.mean(train_matrix[observed])) if np.any(observed) else 3.0
        self.user_means = np.array([
            float(np.mean(row[row > 0])) if np.any(row > 0) else self.global_mean
            for row in train_matrix
        ])
        return self

    def predict_one(self, user_id: int, item_id: int) -> float:
        return float(np.clip(self.user_means[user_id], 1.0, 5.0))


def evaluate_predictions(model, test_matrix: np.ndarray) -> Dict[str, float]:
    """Compute held-out RMSE and MAE across all test interactions."""
    test_users, test_items = np.where(test_matrix > 0)
    if len(test_users) == 0:
        raise ValueError("test_matrix contains zero held-out entries")

    errors = []
    for u, i in zip(test_users, test_items):
        pred = model.predict_one(int(u), int(i))
        errors.append(float(test_matrix[u, i]) - pred)

    err_arr = np.array(errors, dtype=np.float64)
    return {
        "rmse": round(float(np.sqrt(np.mean(err_arr ** 2))), 4),
        "mae": round(float(np.mean(np.abs(err_arr))), 4),
    }


if __name__ == "__main__":
    train_m, test_m, titles = generate_ratings_dataset(
        n_users=140, n_latent=4, density=0.32, test_ratio=0.20, random_state=42
    )

    models = {
        "User-Mean Baseline": GlobalMeanBaseline().fit(train_m),
        "User-Based CF (k=15)": UserBasedCF(n_neighbors=15, min_common_items=2).fit(train_m),
        "Matrix Factorization SVD": MatrixFactorizationSVD(
            n_factors=5, lr=0.015, reg=0.12, n_epochs=70, random_state=42
        ).fit(train_m),
    }

    print("=" * 60)
    print("       RECOMMENDER SYSTEM BENCHMARK (HELD-OUT RATINGS)")
    print("=" * 60)
    print(f"{'Model':<28s} {'Test RMSE':>14s} {'Test MAE':>14s}")
    print("-" * 60)
    for name, model in models.items():
        metrics = evaluate_predictions(model, test_m)
        print(f"{name:<28s} {metrics['rmse']:>14.4f} {metrics['mae']:>14.4f}")

    # Show Sample User #5 history vs personalized SVD recommendations
    sample_user = 5
    watched_idx = np.where(train_m[sample_user] > 0)[0]
    print(f"\n--- Sample User #{sample_user} Observed History ---")
    for idx in watched_idx[:5]:
        print(f"  Rated {train_m[sample_user, idx]:.1f}/5.0 -> {titles[idx]}")

    print(f"\n--- Top-5 Recommended Unseen Movies (Matrix Factorization SVD) ---")
    svd_model = models["Matrix Factorization SVD"]
    for rank, (item_id, score) in enumerate(svd_model.recommend(sample_user, top_n=5), start=1):
        print(f"  #{rank} {titles[item_id]:<34s} (Predicted: {score:.2f}/5.0)")
