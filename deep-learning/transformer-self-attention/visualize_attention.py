"""
End-to-End Transformer Forward Pass & Attention Weight Visualizer
Tokenizes a sample sentence, computes contextualized embeddings via stacked
Transformer encoder layers, measures representation shift & attention entropy,
and renders ASCII attention heatmaps for bidirectional vs causal masking.
"""

from typing import Dict, List, Tuple
import numpy as np

try:
    from .embeddings import TokenEmbedding, SinusoidalPositionalEncoding, create_causal_mask
    from .encoder_block import TransformerEncoder
except ImportError:
    from embeddings import TokenEmbedding, SinusoidalPositionalEncoding, create_causal_mask
    from encoder_block import TransformerEncoder


def build_vocab(tokens: List[str]) -> Dict[str, int]:
    """Create deterministic vocabulary mapping including <PAD> and <UNK>."""
    vocab = {"<PAD>": 0, "<UNK>": 1}
    for token in tokens:
        if token not in vocab:
            vocab[token] = len(vocab)
    return vocab


def tokenize(sentence: str, vocab: Dict[str, int]) -> Tuple[List[str], np.ndarray]:
    """Whitespace lowercase tokenizer returning token strings and 2D ID array."""
    words = sentence.lower().strip().split()
    ids = [vocab.get(w, vocab["<UNK>"]) for w in words]
    return words, np.array([ids], dtype=np.int64)


def attention_entropy(weights: np.ndarray) -> float:
    """Compute average Shannon entropy (nats) of attention weight distributions."""
    clipped = np.clip(weights, 1e-12, 1.0)
    entropy = -np.sum(clipped * np.log(clipped), axis=-1)
    return float(np.mean(entropy))


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two 1D vectors."""
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denom) if denom > 0 else 0.0


def render_ascii_heatmap(weights_2d: np.ndarray, tokens: List[str]) -> str:
    """
    Render a 2D attention weight matrix (seq_len, seq_len) with aligned numeric values.
    """
    header = " " * 11 + " ".join(f"{t[:5]:>5s}" for t in tokens)
    lines = [header, " " * 11 + "-" * (6 * len(tokens) - 1)]

    for i, tok in enumerate(tokens):
        row_cells = [f"{float(weights_2d[i, j]):5.2f}" for j in range(len(tokens))]
        lines.append(f"{tok[:8]:>8s} | " + " ".join(row_cells))

    return "\n".join(lines)


def run_demo() -> None:
    """Execute end-to-end Transformer encoder demonstration and print diagnostics."""
    sentence = "the quick fox jumps over the lazy dog"
    words = sentence.split()
    vocab = build_vocab(words)
    tokens, token_ids = tokenize(sentence, vocab)

    d_model = 64
    num_heads = 4
    num_layers = 2
    d_ff = 256

    embedder = TokenEmbedding(vocab_size=len(vocab), d_model=d_model, random_state=42)
    pos_enc = SinusoidalPositionalEncoding(d_model=d_model, max_len=128)
    encoder = TransformerEncoder(
        num_layers=num_layers,
        d_model=d_model,
        num_heads=num_heads,
        d_ff=d_ff,
        random_state=42
    )

    x_tok = embedder.forward(token_ids)
    x_pos = pos_enc.forward(x_tok)

    # 1. Bidirectional self-attention
    encoded_bi, attns_bi = encoder.forward(x_pos, mask=None)

    # 2. Causal masked self-attention
    causal_mask = create_causal_mask(seq_len=len(tokens))
    encoded_causal, attns_causal = encoder.forward(x_pos, mask=causal_mask)

    # Compare contextualization of repeated word "the" at pos 0 vs pos 5
    sim_before = cosine_similarity(x_pos[0, 0], x_pos[0, 5])
    sim_after = cosine_similarity(encoded_bi[0, 0], encoded_bi[0, 5])

    print("=" * 68)
    print("       TRANSFORMER ENCODER & MULTI-HEAD ATTENTION DEMO")
    print("=" * 68)
    print(f"Input Sentence       : '{sentence}'")
    print(f"Architecture         : {num_layers} Layers | d_model={d_model} | {num_heads} Heads | d_ff={d_ff}")
    print(f"Output Tensor Shape  : {encoded_bi.shape}")
    print(f"Repeated Token ('the' @ pos 0 vs pos 5) Cosine Similarity:")
    print(f"  - Input Embedding + PE : {sim_before:.4f}")
    print(f"  - Contextualized Output: {sim_after:.4f}")
    print(f"Attention Mean Entropy:")
    print(f"  - Layer 1 Bidirectional: {attention_entropy(attns_bi[0]):.4f} nats")
    print(f"  - Layer 1 Causal Masked: {attention_entropy(attns_causal[0]):.4f} nats")

    print("\n--- Layer 1 Head 0: Bidirectional Attention Weights ---")
    print(render_ascii_heatmap(attns_bi[0][0, 0], tokens))

    print("\n--- Layer 1 Head 0: Causal Masked Attention Weights ---")
    print(render_ascii_heatmap(attns_causal[0][0, 0], tokens))


if __name__ == "__main__":
    run_demo()
