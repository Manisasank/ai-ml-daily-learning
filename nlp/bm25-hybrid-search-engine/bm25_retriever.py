"""
Okapi BM25 Sparse Retrieval Engine
Implements inverted indexing, Robertson-Sparck Jones IDF weighting,
term frequency saturation (k1), and document length normalization (b).
"""

from collections import Counter
import math
from typing import Dict, List, Tuple

try:
    from .corpus import Document, tokenize, load_aiml_corpus
except ImportError:
    from corpus import Document, tokenize, load_aiml_corpus


class BM25Retriever:
    """Okapi BM25 sparse keyword search index."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        if k1 < 0:
            raise ValueError(f"k1 must be non-negative, got {k1}")
        if not 0.0 <= b <= 1.0:
            raise ValueError(f"b must be in [0, 1], got {b}")

        self.k1 = k1
        self.b = b
        self.documents: List[Document] = []
        self.doc_term_freqs: List[Counter] = []
        self.doc_lengths: List[int] = []
        self.avg_doc_len: float = 0.0
        self.idf: Dict[str, float] = {}

    def fit(self, documents: List[Document]) -> "BM25Retriever":
        """Build inverted document statistics and IDF scores over corpus."""
        if not documents:
            raise ValueError("Cannot fit BM25Retriever on an empty corpus.")

        self.documents = list(documents)
        self.doc_term_freqs = []
        self.doc_lengths = []
        doc_freq: Counter = Counter()

        for doc in self.documents:
            tokens = tokenize(f"{doc.title} {doc.content}")
            tf = Counter(tokens)
            self.doc_term_freqs.append(tf)
            self.doc_lengths.append(len(tokens))
            for term in tf.keys():
                doc_freq[term] += 1

        n_docs = len(self.documents)
        self.avg_doc_len = sum(self.doc_lengths) / n_docs if n_docs > 0 else 0.0

        # Smooth BM25 IDF preventing negative weights on very common terms
        self.idf = {
            term: math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            for term, df in doc_freq.items()
        }
        return self

    def score_document(self, query_tokens: List[str], doc_idx: int) -> float:
        """Compute BM25 relevance score of a single indexed document."""
        tf_map = self.doc_term_freqs[doc_idx]
        doc_len = self.doc_lengths[doc_idx]
        norm_factor = 1.0 - self.b + self.b * (doc_len / max(self.avg_doc_len, 1e-9))

        score = 0.0
        for term in query_tokens:
            if term not in tf_map:
                continue
            tf = tf_map[term]
            numerator = tf * (self.k1 + 1.0)
            denominator = tf + self.k1 * norm_factor
            score += self.idf.get(term, 0.0) * (numerator / denominator)
        return score

    def search(self, query: str, top_k: int = 5) -> List[Tuple[Document, float]]:
        """Rank documents by descending BM25 relevance score."""
        if not self.documents:
            raise ValueError("BM25Retriever must be fitted before calling search().")
        if top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}")

        query_tokens = tokenize(query)
        scored = [
            (doc, self.score_document(query_tokens, idx))
            for idx, doc in enumerate(self.documents)
        ]
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]


if __name__ == "__main__":
    docs = load_aiml_corpus()
    retriever = BM25Retriever(k1=1.5, b=0.75).fit(docs)
    results = retriever.search("bm25 term frequency length normalization", top_k=3)
    print("Top BM25 search hits:")
    for rank, (doc, score) in enumerate(results, start=1):
        print(f"  #{rank} [{doc.doc_id}] {doc.title} -> score={score:.4f}")
