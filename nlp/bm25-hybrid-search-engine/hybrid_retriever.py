"""
Vector Cosine Retriever & Reciprocal Rank Fusion (RRF) Hybrid Search
Combines character-ngram & word TF-IDF cosine similarity with Okapi BM25
using uncalibrated Reciprocal Rank Fusion.
"""

from collections import Counter
import math
from typing import Dict, List, Tuple
import numpy as np

try:
    from .corpus import Document, tokenize, load_aiml_corpus
    from .bm25_retriever import BM25Retriever
except ImportError:
    from corpus import Document, tokenize, load_aiml_corpus
    from bm25_retriever import BM25Retriever


def extract_hybrid_terms(text: str, char_ngram: int = 4) -> List[str]:
    """
    Extract word tokens plus character n-grams for subword morphological matching.
    """
    words = tokenize(text, remove_stopwords=True)
    terms = list(words)
    for word in words:
        if len(word) >= char_ngram:
            for idx in range(len(word) - char_ngram + 1):
                terms.append(f"#{word[idx:idx + char_ngram]}#")
    return terms


class VectorCosineRetriever:
    """L2-normalized TF-IDF vector retriever supporting subword n-grams."""

    def __init__(self, char_ngram: int = 4) -> None:
        self.char_ngram = char_ngram
        self.documents: List[Document] = []
        self.vocab: Dict[str, int] = {}
        self.idf_vec: np.ndarray = np.array([])
        self.doc_matrix: np.ndarray = np.array([])

    def _vectorize(self, term_counts: Counter) -> np.ndarray:
        vec = np.zeros(len(self.vocab), dtype=np.float64)
        for term, count in term_counts.items():
            idx = self.vocab.get(term)
            if idx is not None and count > 0:
                # Sublinear TF scaling * smoothed IDF
                vec[idx] = (1.0 + math.log(count)) * self.idf_vec[idx]
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec

    def fit(self, documents: List[Document]) -> "VectorCosineRetriever":
        """Build vocabulary, IDF weights, and L2-normalized document matrix."""
        if not documents:
            raise ValueError("Cannot fit VectorCosineRetriever on an empty corpus.")

        self.documents = list(documents)
        doc_terms = [extract_hybrid_terms(f"{d.title} {d.content}", self.char_ngram) for d in self.documents]
        doc_counters = [Counter(terms) for terms in doc_terms]

        df_counts: Counter = Counter()
        for counter in doc_counters:
            for term in counter.keys():
                df_counts[term] += 1

        sorted_terms = sorted(df_counts.keys())
        self.vocab = {term: idx for idx, term in enumerate(sorted_terms)}

        n_docs = len(self.documents)
        self.idf_vec = np.array(
            [math.log((1.0 + n_docs) / (1.0 + df_counts[term])) + 1.0 for term in sorted_terms],
            dtype=np.float64
        )
        self.doc_matrix = np.vstack([self._vectorize(cnt) for cnt in doc_counters])
        return self

    def search(self, query: str, top_k: int = 5) -> List[Tuple[Document, float]]:
        """Rank documents by cosine similarity against normalized query vector."""
        if not self.documents:
            raise ValueError("VectorCosineRetriever must be fitted before calling search().")
        if top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}")

        query_terms = extract_hybrid_terms(query, self.char_ngram)
        query_vec = self._vectorize(Counter(query_terms))
        similarities = self.doc_matrix @ query_vec

        ranked_indices = np.argsort(similarities)[::-1][:top_k]
        return [(self.documents[int(idx)], float(similarities[idx])) for idx in ranked_indices]


class HybridRRFRetriever:
    """Fuses sparse BM25 and subword vector cosine rankings via Reciprocal Rank Fusion."""

    def __init__(self, rrf_k: int = 60, bm25_k1: float = 1.5, bm25_b: float = 0.75) -> None:
        if rrf_k <= 0:
            raise ValueError(f"rrf_k must be positive, got {rrf_k}")
        self.rrf_k = rrf_k
        self.bm25 = BM25Retriever(k1=bm25_k1, b=bm25_b)
        self.vector = VectorCosineRetriever()
        self.doc_lookup: Dict[str, Document] = {}

    def fit(self, documents: List[Document]) -> "HybridRRFRetriever":
        """Index documents in both sparse and vector retrievers."""
        self.bm25.fit(documents)
        self.vector.fit(documents)
        self.doc_lookup = {doc.doc_id: doc for doc in documents}
        return self

    def search(self, query: str, top_k: int = 5) -> List[Tuple[Document, float]]:
        """
        Merge BM25 and Vector rankings using RRF score = sum(1 / (rrf_k + rank)).
        """
        if not self.doc_lookup:
            raise ValueError("HybridRRFRetriever must be fitted before calling search().")

        pool_size = len(self.doc_lookup)
        bm25_hits = self.bm25.search(query, top_k=pool_size)
        vector_hits = self.vector.search(query, top_k=pool_size)

        rrf_scores: Dict[str, float] = {doc_id: 0.0 for doc_id in self.doc_lookup}

        for rank, (doc, score) in enumerate(bm25_hits, start=1):
            if score > 0:
                rrf_scores[doc.doc_id] += 1.0 / (self.rrf_k + rank)

        for rank, (doc, score) in enumerate(vector_hits, start=1):
            if score > 0:
                rrf_scores[doc.doc_id] += 1.0 / (self.rrf_k + rank)

        sorted_ids = sorted(rrf_scores.items(), key=lambda item: item[1], reverse=True)[:top_k]
        return [(self.doc_lookup[doc_id], score) for doc_id, score in sorted_ids]


if __name__ == "__main__":
    docs = load_aiml_corpus()
    hybrid = HybridRRFRetriever(rrf_k=60).fit(docs)
    query = "normalize transformer hidden layers and stabilize attention"
    hits = hybrid.search(query, top_k=3)
    print(f"Hybrid RRF query: '{query}'")
    for rank, (doc, score) in enumerate(hits, start=1):
        print(f"  #{rank} [{doc.doc_id}] {doc.title} -> rrf_score={score:.5f}")
