"""
Word2Vec Semantic Clustering Evaluation & ASCII PCA Projection CLI
Trains SGNS embeddings, verifies semantic nearest-neighbor grouping across
Royalty, Capitals, and ML/NLP clusters, and plots a 2D PCA semantic map.
"""

from typing import Dict, List
import numpy as np

try:
    from .corpus_builder import VocabAndSampler, build_corpus
    from .skipgram_model import Word2VecSGNS
    from .embedding_ops import EmbeddingSpace
except ImportError:
    from corpus_builder import VocabAndSampler, build_corpus
    from skipgram_model import Word2VecSGNS
    from embedding_ops import EmbeddingSpace


SEMANTIC_CLUSTERS: Dict[str, List[str]] = {
    "Royalty": ["king", "queen", "prince", "princess", "palace", "crown"],
    "Capitals": ["paris", "berlin", "rome", "madrid", "tokyo", "seoul"],
    "ML_NLP": ["neural", "network", "gradient", "descent", "attention", "transformer"],
}


def compute_cluster_cohesion(space: EmbeddingSpace, clusters: Dict[str, List[str]]) -> Dict[str, float]:
    """
    Compare mean intra-cluster cosine similarity against mean inter-cluster similarity.
    """
    intra_sims = []
    inter_sims = []
    all_words = [(cname, w) for cname, words in clusters.items() for w in words]

    for i, (c1, w1) in enumerate(all_words):
        for j in range(i + 1, len(all_words)):
            c2, w2 = all_words[j]
            sim = space.cosine_similarity(w1, w2)
            if c1 == c2:
                intra_sims.append(sim)
            else:
                inter_sims.append(sim)

    mean_intra = float(np.mean(intra_sims))
    mean_inter = float(np.mean(inter_sims))
    return {
        "intra_cluster_similarity": round(mean_intra, 4),
        "inter_cluster_similarity": round(mean_inter, 4),
        "separation_margin": round(mean_intra - mean_inter, 4),
    }


def project_2d_pca(vectors: np.ndarray) -> np.ndarray:
    """Mean-center and project vectors onto top 2 eigenvectors of covariance."""
    centered = vectors - np.mean(vectors, axis=0)
    cov = (centered.T @ centered) / max(len(vectors) - 1, 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    top2 = eigvecs[:, np.argsort(eigvals)[::-1][:2]]
    return centered @ top2


def render_word_map(space: EmbeddingSpace, words: List[str], width: int = 58, height: int = 18) -> str:
    """Render 2D PCA semantic word map in ASCII."""
    vecs = np.vstack([space.get_vector(w) for w in words])
    coords = project_2d_pca(vecs)

    x_min, x_max = float(np.min(coords[:, 0])), float(np.max(coords[:, 0]))
    y_min, y_max = float(np.min(coords[:, 1])), float(np.max(coords[:, 1]))

    grid = [[" " for _ in range(width)] for _ in range(height)]
    for word, (x, y) in zip(words, coords):
        col = int((x - x_min) / (x_max - x_min + 1e-9) * (width - len(word) - 1))
        row = int((y_max - y) / (y_max - y_min + 1e-9) * (height - 1))
        for offset, ch in enumerate(word):
            if 0 <= col + offset < width:
                grid[row][col + offset] = ch

    border = "+" + "-" * width + "+"
    body = [f"|{''.join(r)}|" for r in grid]
    return "\n".join([border, *body, border])


if __name__ == "__main__":
    corpus = build_corpus(repeat=12)
    sampler = VocabAndSampler(corpus)
    pairs = sampler.generate_skipgram_pairs(window_size=3)

    model = Word2VecSGNS(
        vocab_size=sampler.vocab_size,
        embedding_dim=32,
        neg_samples=5,
        lr=0.06,
        epochs=25,
        random_state=42,
    ).fit(pairs, sampler.neg_probs)

    space = EmbeddingSpace(model.get_embeddings(), sampler.word_to_id, sampler.id_to_word)
    cohesion = compute_cluster_cohesion(space, SEMANTIC_CLUSTERS)

    print("=" * 64)
    print("        WORD2VEC SKIP-GRAM NEGATIVE SAMPLING EVALUATION")
    print("=" * 64)
    print(f"SGNS Training Loss         : {model.loss_history_[0]:.4f} -> {model.loss_history_[-1]:.4f}")
    print(f"Intra-Cluster Cosine Sim   : {cohesion['intra_cluster_similarity']:.4f}")
    print(f"Inter-Cluster Cosine Sim   : {cohesion['inter_cluster_similarity']:.4f}")
    print(f"Semantic Separation Margin : +{cohesion['separation_margin']:.4f}")

    print("\n--- Nearest Neighbor Queries ---")
    for probe in ["king", "paris", "neural", "decision"]:
        neighbors = ", ".join(f"{w} ({s:.2f})" for w, s in space.most_similar(probe, top_k=3))
        print(f"  {probe:<10s} -> {neighbors}")

    focus_words = ["king", "queen", "palace", "paris", "berlin", "tokyo", "neural", "gradient", "attention"]
    print("\n--- 2D PCA Semantic Embedding Map ---")
    print(render_word_map(space, focus_words))
