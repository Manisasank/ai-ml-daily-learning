"""
Biased Matrix Factorization (Funk-SVD) Recommender via Regularized SGD
Learns user/item biases and latent taste embeddings minimizing L2-regularized
squared error over observed ratings.
"""

from typing import List, Tuple
import numpy as np

try:
    from .ratings_generator import generate_ratings_dataset
except ImportError:
    from ratings_generator import generate_ratings_dataset


class MatrixFactorizationSVD:
    """Biased Matrix Factorization trained via Stochastic Gradient Descent."""

    def __init__(
        self,
        n_factors: int = 8,
        lr: float = 0.02,
        reg: float = 0.05,
        n_epochs: int = 60,
        random_state: int = 42,
    ) -> None:
        if n_factors <= 0:
            raise ValueError(f"n_factors must be positive, got {n_factors}")
        if lr <= 0 or reg < 0:
            raise ValueError("lr must be > 0 and reg must be >= 0")

        self.n_factors = n_factors
        self.lr = lr
        self.reg = reg
        self.n_epochs = n_epochs
        self.random_state = random_state

        self.global_mean: float = 0.0
        self.user_bias: np.ndarray = np.array([])
        self.item_bias: np.ndarray = np.array([])
        self.user_factors: np.ndarray = np.array([])
        self.item_factors: np.ndarray = np.array([])
        self.train_matrix: np.ndarray = np.array([])
        self.loss_history_: List[float] = []

    def fit(self, train_matrix: np.ndarray) -> "MatrixFactorizationSVD":
        """Optimize biases and latent vectors over observed entries."""
        if train_matrix.ndim != 2 or train_matrix.size == 0:
            raise ValueError("train_matrix must be a non-empty 2D array")

        self.train_matrix = train_matrix.astype(np.float64, copy=True)
        n_users, n_items = self.train_matrix.shape
        obs_users, obs_items = np.where(self.train_matrix > 0)
        if len(obs_users) == 0:
            raise ValueError("train_matrix has zero observed ratings")

        self.global_mean = float(np.mean(self.train_matrix[obs_users, obs_items]))

        rng = np.random.RandomState(self.random_state)
        self.user_bias = np.zeros(n_users, dtype=np.float64)
        self.item_bias = np.zeros(n_items, dtype=np.float64)
        scale = 1.0 / np.sqrt(self.n_factors)
        self.user_factors = rng.normal(0.0, scale, size=(n_users, self.n_factors))
        self.item_factors = rng.normal(0.0, scale, size=(n_items, self.n_factors))

        samples = list(zip(obs_users.tolist(), obs_items.tolist(), self.train_matrix[obs_users, obs_items].tolist()))
        self.loss_history_ = []

        for _ in range(self.n_epochs):
            rng.shuffle(samples)
            sq_err_sum = 0.0

            for u, i, r_ui in samples:
                pred = self.global_mean + self.user_bias[u] + self.item_bias[i] + float(
                    np.dot(self.user_factors[u], self.item_factors[i])
                )
                err = r_ui - pred
                sq_err_sum += err * err

                # Update biases and latent vectors simultaneously from pre-update copy
                p_u = self.user_factors[u].copy()
                q_i = self.item_factors[i].copy()

                self.user_bias[u] += self.lr * (err - self.reg * self.user_bias[u])
                self.item_bias[i] += self.lr * (err - self.reg * self.item_bias[i])
                self.user_factors[u] += self.lr * (err * q_i - self.reg * p_u)
                self.item_factors[i] += self.lr * (err * p_u - self.reg * q_i)

            rmse = float(np.sqrt(sq_err_sum / len(samples)))
            self.loss_history_.append(rmse)

        return self

    def predict_one(self, user_id: int, item_id: int) -> float:
        """Predict rating for a single (user_id, item_id) pair clipped to [1.0, 5.0]."""
        if self.user_factors.size == 0:
            raise ValueError("MatrixFactorizationSVD must be fitted before predict_one()")

        raw_pred = (
            self.global_mean
            + self.user_bias[user_id]
            + self.item_bias[item_id]
            + float(np.dot(self.user_factors[user_id], self.item_factors[item_id]))
        )
        return float(np.clip(raw_pred, 1.0, 5.0))

    def recommend(self, user_id: int, top_n: int = 5) -> List[Tuple[int, float]]:
        """Recommend top_n unrated movies for a given user."""
        unrated = np.where(self.train_matrix[user_id] == 0)[0]
        scored = [(int(item_id), self.predict_one(user_id, int(item_id))) for item_id in unrated]
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:top_n]


if __name__ == "__main__":
    train_m, _, titles = generate_ratings_dataset()
    mf = MatrixFactorizationSVD(n_factors=6, lr=0.02, reg=0.08, n_epochs=60, random_state=42).fit(train_m)
    print(f"Training RMSE progression: {mf.loss_history_[0]:.4f} -> {mf.loss_history_[-1]:.4f}")
    recs = mf.recommend(user_id=0, top_n=5)
    print("Top-5 Matrix Factorization SVD recommendations for User #0:")
    for item_id, score in recs:
        print(f"  - {titles[item_id]:<34s} (predicted: {score:.2f})")
