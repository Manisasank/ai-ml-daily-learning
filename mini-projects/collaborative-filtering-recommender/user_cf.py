"""
User-Based Neighborhood Collaborative Filtering
Computes mean-centered user-user cosine similarities and predicts missing
ratings using Top-K weighted neighbor deviations.
"""

from typing import List, Tuple
import numpy as np

try:
    from .ratings_generator import generate_ratings_dataset
except ImportError:
    from ratings_generator import generate_ratings_dataset


class UserBasedCF:
    """User-user collaborative filtering with mean-centered cosine similarity."""

    def __init__(self, n_neighbors: int = 15, min_common_items: int = 2) -> None:
        if n_neighbors <= 0:
            raise ValueError(f"n_neighbors must be positive, got {n_neighbors}")
        if min_common_items <= 0:
            raise ValueError(f"min_common_items must be positive, got {min_common_items}")

        self.k = n_neighbors
        self.min_common_items = min_common_items
        self.train_matrix: np.ndarray = np.array([])
        self.user_means: np.ndarray = np.array([])
        self.global_mean: float = 0.0
        self.similarity_matrix: np.ndarray = np.array([])

    def fit(self, train_matrix: np.ndarray) -> "UserBasedCF":
        """Compute user baseline means and pairwise mean-centered cosine similarities."""
        if train_matrix.ndim != 2 or train_matrix.size == 0:
            raise ValueError("train_matrix must be a non-empty 2D array")

        self.train_matrix = train_matrix.astype(np.float64, copy=True)
        observed = self.train_matrix > 0
        self.global_mean = float(np.mean(self.train_matrix[observed])) if np.any(observed) else 3.0

        n_users = self.train_matrix.shape[0]
        self.user_means = np.full(n_users, self.global_mean, dtype=np.float64)
        centered = np.zeros_like(self.train_matrix)

        for u in range(n_users):
            mask = observed[u]
            if np.any(mask):
                self.user_means[u] = float(np.mean(self.train_matrix[u, mask]))
                centered[u, mask] = self.train_matrix[u, mask] - self.user_means[u]

        # Pairwise cosine similarity over shared centered ratings
        sim = np.zeros((n_users, n_users), dtype=np.float64)
        for u in range(n_users):
            for v in range(u + 1, n_users):
                common = observed[u] & observed[v]
                if int(np.sum(common)) < self.min_common_items:
                    continue
                vec_u = centered[u, common]
                vec_v = centered[v, common]
                denom = np.linalg.norm(vec_u) * np.linalg.norm(vec_v)
                if denom > 0:
                    val = float(np.dot(vec_u, vec_v) / denom)
                    sim[u, v] = val
                    sim[v, u] = val

        self.similarity_matrix = sim
        return self

    def predict_one(self, user_id: int, item_id: int) -> float:
        """Predict rating for a single (user_id, item_id) pair."""
        if self.train_matrix.size == 0:
            raise ValueError("UserBasedCF must be fitted before calling predict_one()")

        # Find users who actually rated item_id
        raters = np.where(self.train_matrix[:, item_id] > 0)[0]
        raters = raters[raters != user_id]
        if len(raters) == 0:
            return float(np.clip(self.user_means[user_id], 1.0, 5.0))

        sims = self.similarity_matrix[user_id, raters]
        # Keep strictly positive similarity neighbors up to top-k
        pos_mask = sims > 0
        if not np.any(pos_mask):
            return float(np.clip(self.user_means[user_id], 1.0, 5.0))

        pos_raters = raters[pos_mask]
        pos_sims = sims[pos_mask]

        if len(pos_sims) > self.k:
            top_idx = np.argsort(pos_sims)[::-1][:self.k]
            pos_raters = pos_raters[top_idx]
            pos_sims = pos_sims[top_idx]

        deviations = self.train_matrix[pos_raters, item_id] - self.user_means[pos_raters]
        pred = self.user_means[user_id] + np.dot(pos_sims, deviations) / np.sum(pos_sims)
        return float(np.clip(pred, 1.0, 5.0))

    def recommend(self, user_id: int, top_n: int = 5) -> List[Tuple[int, float]]:
        """Recommend top_n unrated items sorted by predicted score descending."""
        unrated_items = np.where(self.train_matrix[user_id] == 0)[0]
        scored = [(int(item_id), self.predict_one(user_id, int(item_id))) for item_id in unrated_items]
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:top_n]


if __name__ == "__main__":
    train_m, test_m, titles = generate_ratings_dataset()
    cf = UserBasedCF(n_neighbors=15, min_common_items=2).fit(train_m)
    recs = cf.recommend(user_id=0, top_n=5)
    print("Top-5 User-Based CF recommendations for User #0:")
    for item_id, score in recs:
        print(f"  - {titles[item_id]:<34s} (predicted: {score:.2f})")
