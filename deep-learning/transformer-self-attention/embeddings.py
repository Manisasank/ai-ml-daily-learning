"""
Token Embeddings, Sinusoidal Positional Encoding, and Attention Masks
Implemented from scratch in NumPy following Vaswani et al. (2017).
"""

from typing import Tuple
import numpy as np


class TokenEmbedding:
    """Lookup table mapping discrete token IDs to scaled dense vectors."""

    def __init__(self, vocab_size: int, d_model: int, random_state: int = 42) -> None:
        if vocab_size <= 0:
            raise ValueError(f"vocab_size must be positive, got {vocab_size}")
        if d_model <= 0:
            raise ValueError(f"d_model must be positive, got {d_model}")

        self.vocab_size = vocab_size
        self.d_model = d_model
        rng = np.random.RandomState(random_state)
        # Initialize with unit normal scaled by 1/sqrt(d_model) before embedding scaling
        self.weights = rng.randn(vocab_size, d_model) / np.sqrt(d_model)

    def forward(self, token_ids: np.ndarray) -> np.ndarray:
        """
        Look up embeddings and scale by sqrt(d_model).

        Args:
            token_ids: Integer array of shape (batch_size, seq_len).

        Returns:
            Scaled embedding tensor of shape (batch_size, seq_len, d_model).
        """
        ids = np.asarray(token_ids)
        if ids.ndim != 2:
            raise ValueError(f"token_ids must be 2D (batch, seq_len), got shape {ids.shape}")
        if np.any(ids < 0) or np.any(ids >= self.vocab_size):
            raise ValueError(f"token_ids contain out-of-range indices for vocab_size={self.vocab_size}")

        return self.weights[ids] * np.sqrt(self.d_model)


class SinusoidalPositionalEncoding:
    """
    Deterministic sine/cosine positional encoding matrix.

    PE(pos, 2i)     = sin(pos / 10000^(2i / d_model))
    PE(pos, 2i + 1) = cos(pos / 10000^(2i / d_model))
    """

    def __init__(self, d_model: int, max_len: int = 512) -> None:
        if d_model <= 0 or d_model % 2 != 0:
            raise ValueError(f"d_model must be a positive even integer, got {d_model}")
        if max_len <= 0:
            raise ValueError(f"max_len must be positive, got {max_len}")

        self.d_model = d_model
        self.max_len = max_len
        self.encoding = self._build_encoding_table(max_len, d_model)

    @staticmethod
    def _build_encoding_table(max_len: int, d_model: int) -> np.ndarray:
        positions = np.arange(max_len, dtype=np.float64)[:, np.newaxis]
        div_indices = np.arange(0, d_model, 2, dtype=np.float64)
        div_terms = np.exp(div_indices * (-np.log(10000.0) / d_model))

        pe = np.zeros((max_len, d_model), dtype=np.float64)
        pe[:, 0::2] = np.sin(positions * div_terms)
        pe[:, 1::2] = np.cos(positions * div_terms)
        return pe

    def forward(self, embeddings: np.ndarray) -> np.ndarray:
        """
        Add positional encoding slice to input token embeddings without mutating input.

        Args:
            embeddings: Array of shape (batch_size, seq_len, d_model).

        Returns:
            Position-aware tensor of shape (batch_size, seq_len, d_model).
        """
        if embeddings.ndim != 3:
            raise ValueError(f"Expected 3D tensor (batch, seq_len, d_model), got {embeddings.shape}")
        _, seq_len, d_model = embeddings.shape
        if d_model != self.d_model:
            raise ValueError(f"Embedding dimension mismatch: expected {self.d_model}, got {d_model}")
        if seq_len > self.max_len:
            raise ValueError(f"Sequence length {seq_len} exceeds max_len={self.max_len}")

        return embeddings + self.encoding[:seq_len, :][np.newaxis, :, :]


def create_causal_mask(seq_len: int) -> np.ndarray:
    """
    Create upper-triangular look-ahead mask where masked positions are -1e9.

    Args:
        seq_len: Length of token sequence.

    Returns:
        Mask of shape (1, 1, seq_len, seq_len) broadcastable over batch and heads.
    """
    if seq_len <= 0:
        raise ValueError(f"seq_len must be positive, got {seq_len}")
    upper_tri = np.triu(np.ones((seq_len, seq_len), dtype=np.float64), k=1)
    mask = np.where(upper_tri == 1.0, -1e9, 0.0)
    return mask[np.newaxis, np.newaxis, :, :]


def create_padding_mask(token_ids: np.ndarray, pad_id: int = 0) -> np.ndarray:
    """
    Create additive padding mask blocking attention to <PAD> key positions.

    Args:
        token_ids: Integer array of shape (batch_size, seq_len).
        pad_id: Token index representing padding.

    Returns:
        Mask of shape (batch_size, 1, 1, seq_len) with -1e9 at pad positions.
    """
    ids = np.asarray(token_ids)
    if ids.ndim != 2:
        raise ValueError(f"token_ids must be 2D, got shape {ids.shape}")
    is_pad = (ids == pad_id).astype(np.float64)
    mask = np.where(is_pad == 1.0, -1e9, 0.0)
    return mask[:, np.newaxis, np.newaxis, :]


if __name__ == "__main__":
    sample_ids = np.array([[1, 4, 7, 2, 0], [3, 5, 8, 0, 0]])
    embedder = TokenEmbedding(vocab_size=20, d_model=16, random_state=42)
    pos_encoder = SinusoidalPositionalEncoding(d_model=16, max_len=64)

    tok_emb = embedder.forward(sample_ids)
    pos_emb = pos_encoder.forward(tok_emb)
    causal = create_causal_mask(seq_len=sample_ids.shape[1])
    padding = create_padding_mask(sample_ids, pad_id=0)

    print(f"Token embeddings shape     : {tok_emb.shape}")
    print(f"Position-encoded shape     : {pos_emb.shape}")
    print(f"PE L2 norm at pos=0,1,2    : {np.round(np.linalg.norm(pos_encoder.encoding[:3], axis=1), 4)}")
    print(f"Causal mask shape          : {causal.shape}")
    print(f"Padding mask shape         : {padding.shape}")
    print("Embeddings and masks verification successful.")
