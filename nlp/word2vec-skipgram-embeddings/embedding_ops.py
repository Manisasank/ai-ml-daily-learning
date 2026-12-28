"""
Word Embedding Algebra, Nearest Neighbor Lookup & Semantic Analogy Engine
Provides L2-normalized cosine similarity queries and vector arithmetic (b - a + c).
"""

from typing import Dict, List, Tuple
import numpy as np


class EmbeddingSpace:
    """Immutable query interface over learned word vector embeddings."""

    def __init__(
        self,
        embeddings: np.ndarray,
        word_to_id: Dict[str, int],
        id_to_word: Dict[int, str],
    ) -> None:
        if embeddings.ndim != 2 or embeddings.shape[0] != len(word_to_id):
            raise ValueError("Embeddings rows must match vocabulary size")

        self.word_to_id = dict(word_to_id)
        self.id_to_word = dict(id_to_word)

        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms = np.where(norms > 1e-12, norms, 1.0)
        self.normed = embeddings / norms

    def get_vector(self, word: str) -> np.ndarray:
        """Return unit-normalized embedding vector for `word`."""
        key = word.lower()
        if key not in self.word_to_id:
            raise KeyError(f"Word '{word}' not found in vocabulary")
        return self.normed[self.word_to_id[key]].copy()

    def cosine_similarity(self, word_a: str, word_b: str) -> float:
        """Compute cosine similarity between two vocabulary terms."""
        return float(np.dot(self.get_vector(word_a), self.get_vector(word_b)))

    def most_similar(self, word: str, top_k: int = 5) -> List[Tuple[str, float]]:
        """Find top_k nearest semantic neighbors excluding the query word itself."""
        if top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}")

        query_vec = self.get_vector(word)
        query_id = self.word_to_id[word.lower()]
        sims = self.normed @ query_vec

        ranked = np.argsort(sims)[::-1]
        results: List[Tuple[str, float]] = []
        for idx in ranked:
            idx_int = int(idx)
            if idx_int == query_id:
                continue
            results.append((self.id_to_word[idx_int], round(float(sims[idx_int]), 4)))
            if len(results) == top_k:
                break
        return results

    def analogy(self, a: str, b: str, c: str, top_k: int = 3) -> List[Tuple[str, float]]:
        """
        Solve vector analogy 'a is to b as c is to ?' via unit(v_b - v_a + v_c).
        """
        if top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}")

        target_vec = self.get_vector(b) - self.get_vector(a) + self.get_vector(c)
        norm = np.linalg.norm(target_vec)
        if norm > 1e-12:
            target_vec = target_vec / norm

        excluded = {self.word_to_id[w.lower()] for w in (a, b, c)}
        sims = self.normed @ target_vec
        ranked = np.argsort(sims)[::-1]

        results: List[Tuple[str, float]] = []
        for idx in ranked:
            idx_int = int(idx)
            if idx_int in excluded:
                continue
            results.append((self.id_to_word[idx_int], round(float(sims[idx_int]), 4)))
            if len(results) == top_k:
                break
        return results


if __name__ == "__main__":
    from corpus_builder import VocabAndSampler, build_corpus
    from skipgram_model import Word2VecSGNS

    corpus = build_corpus(repeat=10)
    sampler = VocabAndSampler(corpus)
    pairs = sampler.generate_skipgram_pairs(window_size=3)
    model = Word2VecSGNS(sampler.vocab_size, embedding_dim=32, neg_samples=5, lr=0.06, epochs=25).fit(
        pairs, sampler.neg_probs
    )

    space = EmbeddingSpace(model.get_embeddings(), sampler.word_to_id, sampler.id_to_word)
    print("Nearest neighbors for 'paris':", space.most_similar("paris", top_k=4))
    print("Nearest neighbors for 'neural':", space.most_similar("neural", top_k=4))
    print("Analogy (france -> paris :: germany -> ?):", space.analogy("france", "paris", "germany", top_k=3))
