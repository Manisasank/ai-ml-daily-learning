"""
Word2Vec Skip-Gram with Negative Sampling (SGNS) Training Engine
Pure NumPy implementation with exact analytical binary cross-entropy gradients,
table-based unigram^0.75 negative sampling, and linear learning rate decay.
"""

from typing import List
import numpy as np

try:
    from .corpus_builder import VocabAndSampler, build_corpus
except ImportError:
    from corpus_builder import VocabAndSampler, build_corpus


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid activation."""
    clipped = np.clip(x, -15.0, 15.0)
    return 1.0 / (1.0 + np.exp(-clipped))


class Word2VecSGNS:
    """Skip-Gram with Negative Sampling embedding model."""

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 32,
        neg_samples: int = 5,
        lr: float = 0.05,
        epochs: int = 20,
        random_state: int = 42,
    ) -> None:
        if vocab_size <= 1:
            raise ValueError(f"vocab_size must be > 1, got {vocab_size}")
        if embedding_dim <= 0 or neg_samples <= 0:
            raise ValueError("embedding_dim and neg_samples must be positive")
        if lr <= 0 or epochs <= 0:
            raise ValueError("lr and epochs must be positive")

        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.neg_samples = neg_samples
        self.initial_lr = lr
        self.epochs = epochs
        self.random_state = random_state

        rng = np.random.RandomState(random_state)
        bound = 0.5 / embedding_dim
        self.W_in = rng.uniform(-bound, bound, size=(vocab_size, embedding_dim))
        self.W_out = np.zeros((vocab_size, embedding_dim), dtype=np.float64)
        self.loss_history_: List[float] = []

    def _build_noise_table(self, neg_probs: np.ndarray, rng: np.random.RandomState, table_size: int = 50000) -> np.ndarray:
        """Pre-sample unigram^0.75 index table for O(1) negative sampling."""
        return rng.choice(self.vocab_size, size=table_size, replace=True, p=neg_probs)

    def fit(self, pairs: List[tuple], neg_probs: np.ndarray) -> "Word2VecSGNS":
        """Train input and context embeddings using stochastic gradient descent."""
        if not pairs:
            raise ValueError("Training pairs list cannot be empty")

        rng = np.random.RandomState(self.random_state)
        noise_table = self._build_noise_table(neg_probs, rng=rng)
        table_len = len(noise_table)

        pair_arr = np.asarray(pairs, dtype=np.int64)
        n_pairs = len(pair_arr)
        self.loss_history_ = []

        for epoch in range(self.epochs):
            # Linear learning rate schedule
            progress = epoch / max(self.epochs, 1)
            current_lr = max(self.initial_lr * (1.0 - progress), self.initial_lr * 0.05)

            order = rng.permutation(n_pairs)
            shuffled_pairs = pair_arr[order]
            noise_indices = rng.randint(0, table_len, size=(n_pairs, self.neg_samples))

            epoch_loss = 0.0

            for step in range(n_pairs):
                center_id, context_id = int(shuffled_pairs[step, 0]), int(shuffled_pairs[step, 1])
                neg_ids = noise_table[noise_indices[step]]

                v_w = self.W_in[center_id].copy()
                u_c = self.W_out[context_id].copy()
                u_neg = self.W_out[neg_ids].copy()

                # Forward scores
                pos_prob = float(_sigmoid(np.dot(u_c, v_w)))
                neg_probs_vec = _sigmoid(u_neg @ v_w)

                # Binary cross-entropy loss
                epoch_loss += -np.log(pos_prob + 1e-12) - float(np.sum(np.log(1.0 - neg_probs_vec + 1e-12)))

                # Exact SGNS gradients
                err_pos = pos_prob - 1.0
                err_neg = neg_probs_vec

                grad_v = err_pos * u_c + (err_neg @ u_neg)
                grad_u_pos = err_pos * v_w
                grad_u_neg = np.outer(err_neg, v_w)

                # SGD updates
                self.W_in[center_id] -= current_lr * grad_v
                self.W_out[context_id] -= current_lr * grad_u_pos
                np.add.at(self.W_out, neg_ids, -current_lr * grad_u_neg)

            self.loss_history_.append(float(epoch_loss / n_pairs))

        return self

    def get_embeddings(self) -> np.ndarray:
        """Return averaged (input + output) word representations for improved stability."""
        return 0.5 * (self.W_in + self.W_out)


if __name__ == "__main__":
    corpus = build_corpus(repeat=25)
    sampler = VocabAndSampler(corpus)
    pairs = sampler.generate_skipgram_pairs(window_size=3)

    model = Word2VecSGNS(
        vocab_size=sampler.vocab_size,
        embedding_dim=32,
        neg_samples=5,
        lr=0.05,
        epochs=20,
        random_state=42,
    ).fit(pairs, sampler.neg_probs)

    print(f"SGNS pairs trained : {len(pairs)} per epoch ({model.epochs} epochs)")
    print(f"Loss progression   : {model.loss_history_[0]:.4f} -> {model.loss_history_[-1]:.4f}")
    print(f"Embedding matrix   : {model.get_embeddings().shape}")
