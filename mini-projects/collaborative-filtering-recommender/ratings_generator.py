"""
Synthetic User-Item Movie Ratings Dataset Generator
Synthesizes latent-factor user preferences, item attributes, and sparse
explicit ratings (1.0 - 5.0) for collaborative filtering benchmarks.
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np


GENRE_CATALOG = [
    ("Inception", "Sci-Fi"),
    ("Interstellar", "Sci-Fi"),
    ("The Matrix", "Sci-Fi"),
    ("Blade Runner 2049", "Sci-Fi"),
    ("The Godfather", "Drama"),
    ("Shawshank Redemption", "Drama"),
    ("Parasite", "Drama"),
    ("Whiplash", "Drama"),
    ("The Dark Knight", "Action"),
    ("Mad Max: Fury Road", "Action"),
    ("John Wick", "Action"),
    ("Gladiator", "Action"),
    ("Superbad", "Comedy"),
    ("The Grand Budapest Hotel", "Comedy"),
    ("Knives Out", "Comedy"),
    ("Groundhog Day", "Comedy"),
    ("Spirited Away", "Animation"),
    ("Spider-Verse", "Animation"),
    ("Toy Story", "Animation"),
    ("WALL-E", "Animation"),
]


@dataclass(frozen=True)
class RatingRecord:
    """Immutable single user-item interaction."""
    user_id: int
    item_id: int
    rating: float


def generate_ratings_dataset(
    n_users: int = 120,
    n_latent: int = 4,
    density: float = 0.28,
    test_ratio: float = 0.20,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Synthesize sparse train and test rating matrices (0.0 denotes unobserved).

    Args:
        n_users: Number of simulated users.
        n_latent: Dimensionality of hidden taste factors.
        density: Fraction of user-item pairs observed.
        test_ratio: Fraction of observed ratings held out for evaluation.
        random_state: Seed for reproducibility.

    Returns:
        train_matrix: (n_users, n_items) array with unobserved entries as 0.0.
        test_matrix: (n_users, n_items) array with held-out ground-truth ratings.
        item_titles: List of movie titles aligned with item columns.
    """
    if n_users < 10:
        raise ValueError(f"n_users must be >= 10, got {n_users}")
    if not 0.05 <= density <= 0.9:
        raise ValueError(f"density must be in [0.05, 0.9], got {density}")
    if not 0.05 <= test_ratio <= 0.5:
        raise ValueError(f"test_ratio must be in [0.05, 0.5], got {test_ratio}")

    rng = np.random.RandomState(random_state)
    n_items = len(GENRE_CATALOG)
    item_titles = [f"{title} ({genre})" for title, genre in GENRE_CATALOG]

    # Generate structured latent taste factors aligned deterministically by genre
    genre_axes = {"Sci-Fi": 0, "Drama": 1, "Action": 2, "Comedy": 3, "Animation": 0}
    user_factors = rng.normal(0.0, 0.8, size=(n_users, n_latent))
    item_factors = rng.normal(0.0, 0.8, size=(n_items, n_latent))
    for item_idx, (_, genre) in enumerate(GENRE_CATALOG):
        genre_axis = genre_axes.get(genre, 0) % n_latent
        item_factors[item_idx, genre_axis] += 1.2

    user_bias = rng.normal(0.0, 0.35, size=(n_users, 1))
    item_bias = rng.normal(0.0, 0.35, size=(1, n_items))
    noise = rng.normal(0.0, 0.35, size=(n_users, n_items))

    true_scores = 3.3 + user_bias + item_bias + (user_factors @ item_factors.T) + noise
    clipped_ratings = np.clip(np.round(true_scores * 2.0) / 2.0, 1.0, 5.0)

    # Sample sparse observed mask ensuring each user has at least 2 train ratings
    observed_mask = rng.rand(n_users, n_items) < density
    train_matrix = np.zeros((n_users, n_items), dtype=np.float64)
    test_matrix = np.zeros((n_users, n_items), dtype=np.float64)

    for u in range(n_users):
        obs_items = np.where(observed_mask[u])[0]
        if len(obs_items) < 3:
            obs_items = rng.choice(n_items, size=3, replace=False)

        rng.shuffle(obs_items)
        n_test = max(1, int(round(len(obs_items) * test_ratio)))
        test_idx = obs_items[:n_test]
        train_idx = obs_items[n_test:]

        train_matrix[u, train_idx] = clipped_ratings[u, train_idx]
        test_matrix[u, test_idx] = clipped_ratings[u, test_idx]

    return train_matrix, test_matrix, item_titles


if __name__ == "__main__":
    train_m, test_m, titles = generate_ratings_dataset()
    n_train = int(np.sum(train_m > 0))
    n_test = int(np.sum(test_m > 0))
    mean_train = float(np.mean(train_m[train_m > 0]))

    print(f"Users x Items         : {train_m.shape[0]} x {train_m.shape[1]}")
    print(f"Train observed ratings: {n_train} ({n_train / train_m.size:.1%} density)")
    print(f"Test held-out ratings : {n_test}")
    print(f"Mean train rating     : {mean_train:.2f} / 5.0")
