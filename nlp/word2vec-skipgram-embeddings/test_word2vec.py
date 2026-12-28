"""Unit tests for Word2Vec Skip-Gram with Negative Sampling."""

import unittest
import numpy as np

from corpus_builder import VocabAndSampler, build_corpus
from skipgram_model import Word2VecSGNS
from embedding_ops import EmbeddingSpace
from evaluate_embeddings import SEMANTIC_CLUSTERS, compute_cluster_cohesion


class TestCorpusAndSampler(unittest.TestCase):
    def test_vocab_and_unigram_distribution(self):
        corpus = build_corpus(repeat=3)
        sampler = VocabAndSampler(corpus)
        self.assertGreater(sampler.vocab_size, 30)
        self.assertAlmostEqual(float(np.sum(sampler.neg_probs)), 1.0, delta=1e-6)

        pairs = sampler.generate_skipgram_pairs(window_size=2)
        self.assertGreater(len(pairs), 500)


class TestWord2VecSGNS(unittest.TestCase):
    def test_training_loss_decreases_and_clusters_separate(self):
        corpus = build_corpus(repeat=10)
        sampler = VocabAndSampler(corpus)
        pairs = sampler.generate_skipgram_pairs(window_size=3)

        model = Word2VecSGNS(
            vocab_size=sampler.vocab_size,
            embedding_dim=24,
            neg_samples=5,
            lr=0.06,
            epochs=20,
            random_state=42,
        ).fit(pairs, sampler.neg_probs)

        self.assertLess(model.loss_history_[-1], model.loss_history_[0])

        space = EmbeddingSpace(model.get_embeddings(), sampler.word_to_id, sampler.id_to_word)
        cohesion = compute_cluster_cohesion(space, SEMANTIC_CLUSTERS)
        self.assertGreater(cohesion["separation_margin"], 0.35)

    def test_unknown_word_raises_key_error(self):
        corpus = build_corpus(repeat=2)
        sampler = VocabAndSampler(corpus)
        emb = np.ones((sampler.vocab_size, 8), dtype=np.float64)
        space = EmbeddingSpace(emb, sampler.word_to_id, sampler.id_to_word)
        with self.assertRaises(KeyError):
            space.most_similar("nonexistent_token_xyz")


if __name__ == "__main__":
    unittest.main()
