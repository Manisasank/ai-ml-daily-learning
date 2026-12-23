"""Unit tests for the BM25 & Hybrid RRF Search Engine."""

import unittest

from corpus import Document, tokenize, load_aiml_corpus, load_benchmark_queries
from bm25_retriever import BM25Retriever
from hybrid_retriever import VectorCosineRetriever, HybridRRFRetriever
from evaluate_retrieval import reciprocal_rank, recall_at_k, ndcg_at_k, evaluate_retriever


class TestCorpusAndTokenizer(unittest.TestCase):
    def test_tokenize_removes_stopwords_and_normalizes(self):
        tokens = tokenize("How is Self-Attention computed in Transformers?")
        self.assertIn("self-attention", tokens)
        self.assertIn("transformers", tokens)
        self.assertNotIn("how", tokens)
        self.assertNotIn("is", tokens)

    def test_tokenize_rejects_non_string(self):
        with self.assertRaises(TypeError):
            tokenize(12345)  # type: ignore[arg-type]


class TestRetrievers(unittest.TestCase):
    def setUp(self):
        self.corpus = load_aiml_corpus()

    def test_bm25_validates_hyperparameters(self):
        with self.assertRaises(ValueError):
            BM25Retriever(k1=-0.5)
        with self.assertRaises(ValueError):
            BM25Retriever(b=1.5)

    def test_bm25_ranks_exact_topic_first(self):
        bm25 = BM25Retriever().fit(self.corpus)
        hits = bm25.search("okapi bm25 saturation k1", top_k=3)
        self.assertEqual(hits[0][0].doc_id, "doc-02")

    def test_vector_retriever_handles_subword_morphology(self):
        vec = VectorCosineRetriever(char_ngram=4).fit(self.corpus)
        hits = vec.search("normalizing layer activations in transformers", top_k=3)
        top_ids = [doc.doc_id for doc, _ in hits]
        self.assertIn("doc-10", top_ids)

    def test_hybrid_rrf_merges_and_achieves_high_mrr(self):
        hybrid = HybridRRFRetriever(rrf_k=60).fit(self.corpus)
        queries = load_benchmark_queries()
        metrics = evaluate_retriever(hybrid, queries, k=3)
        self.assertGreaterEqual(metrics["mrr"], 0.85)
        self.assertGreaterEqual(metrics["recall_at_3"], 0.85)


class TestEvaluationMetrics(unittest.TestCase):
    def test_metric_functions(self):
        self.assertAlmostEqual(reciprocal_rank(["d2", "d1", "d3"], ["d1"]), 0.5)
        self.assertAlmostEqual(reciprocal_rank(["d2", "d3"], ["d1"]), 0.0)
        self.assertAlmostEqual(recall_at_k(["d1", "d2", "d3"], ["d1", "d4"], k=3), 0.5)
        self.assertAlmostEqual(ndcg_at_k(["d1", "d2"], ["d1"], k=2), 1.0)


if __name__ == "__main__":
    unittest.main()
