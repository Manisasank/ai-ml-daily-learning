"""
Retrieval Evaluation Benchmark (MRR, Recall@K, nDCG@K) & Search CLI
Compares Okapi BM25, Subword TF-IDF Cosine, and Hybrid Reciprocal Rank Fusion.
"""

import math
from typing import Dict, List, Sequence

try:
    from .corpus import load_aiml_corpus, load_benchmark_queries
    from .bm25_retriever import BM25Retriever
    from .hybrid_retriever import VectorCosineRetriever, HybridRRFRetriever
except ImportError:
    from corpus import load_aiml_corpus, load_benchmark_queries
    from bm25_retriever import BM25Retriever
    from hybrid_retriever import VectorCosineRetriever, HybridRRFRetriever


def reciprocal_rank(retrieved_ids: Sequence[str], relevant_ids: Sequence[str]) -> float:
    """Compute reciprocal rank (1 / first_hit_rank) or 0.0 if absent."""
    relevant_set = set(relevant_ids)
    for idx, doc_id in enumerate(retrieved_ids, start=1):
        if doc_id in relevant_set:
            return 1.0 / idx
    return 0.0


def recall_at_k(retrieved_ids: Sequence[str], relevant_ids: Sequence[str], k: int) -> float:
    """Fraction of ground-truth relevant documents appearing in top-k."""
    if not relevant_ids:
        return 0.0
    hits = len(set(retrieved_ids[:k]) & set(relevant_ids))
    return hits / len(set(relevant_ids))


def ndcg_at_k(retrieved_ids: Sequence[str], relevant_ids: Sequence[str], k: int) -> float:
    """Normalized Discounted Cumulative Gain at cutoff k with binary relevance."""
    relevant_set = set(relevant_ids)
    dcg = 0.0
    for idx, doc_id in enumerate(retrieved_ids[:k], start=1):
        if doc_id in relevant_set:
            dcg += 1.0 / math.log2(idx + 1)

    ideal_hits = min(len(relevant_set), k)
    idcg = sum(1.0 / math.log2(idx + 1) for idx in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def evaluate_retriever(retriever, queries: List[Dict[str, object]], k: int = 3) -> Dict[str, float]:
    """Compute mean MRR, Recall@1, Recall@K, and nDCG@K over benchmark queries."""
    mrr_scores, r1_scores, rk_scores, ndcg_scores = [], [], [], []

    for item in queries:
        query_text = str(item["query"])
        relevant_ids = list(item["relevant"])
        hits = retriever.search(query_text, top_k=k)
        retrieved_ids = [doc.doc_id for doc, _ in hits]

        mrr_scores.append(reciprocal_rank(retrieved_ids, relevant_ids))
        r1_scores.append(recall_at_k(retrieved_ids, relevant_ids, k=1))
        rk_scores.append(recall_at_k(retrieved_ids, relevant_ids, k=k))
        ndcg_scores.append(ndcg_at_k(retrieved_ids, relevant_ids, k=k))

    n = max(len(queries), 1)
    return {
        "mrr": round(sum(mrr_scores) / n, 4),
        "recall_at_1": round(sum(r1_scores) / n, 4),
        f"recall_at_{k}": round(sum(rk_scores) / n, 4),
        f"ndcg_at_{k}": round(sum(ndcg_scores) / n, 4),
    }


if __name__ == "__main__":
    corpus = load_aiml_corpus()
    queries = load_benchmark_queries()

    retrievers = {
        "Okapi BM25": BM25Retriever(k1=1.5, b=0.75).fit(corpus),
        "Subword TF-IDF Cosine": VectorCosineRetriever(char_ngram=4).fit(corpus),
        "Hybrid RRF (BM25+Vec)": HybridRRFRetriever(rrf_k=60).fit(corpus),
    }

    print("=" * 68)
    print("          RAG RETRIEVER BENCHMARK (N=12 Docs, Q=8 Queries)")
    print("=" * 68)
    print(f"{'Retriever':<24s} {'MRR':>10s} {'Recall@1':>10s} {'Recall@3':>10s} {'nDCG@3':>10s}")
    print("-" * 68)

    for name, engine in retrievers.items():
        metrics = evaluate_retriever(engine, queries, k=3)
        print(
            f"{name:<24s} {metrics['mrr']:>10.4f} {metrics['recall_at_1']:>10.4f} "
            f"{metrics['recall_at_3']:>10.4f} {metrics['ndcg_at_3']:>10.4f}"
        )

    demo_query = "stabilize transformer backpropagation gradients"
    hybrid = retrievers["Hybrid RRF (BM25+Vec)"]
    print(f"\nDemo Query: '{demo_query}'")
    for rank, (doc, score) in enumerate(hybrid.search(demo_query, top_k=3), start=1):
        print(f"  #{rank} [{doc.doc_id}] ({doc.topic}) {doc.title} — RRF={score:.5f}")
