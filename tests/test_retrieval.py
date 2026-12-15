import unittest

import numpy as np

from medrag.arabic import tokenize
from medrag.config import AppConfig, GateConfig
from medrag.data import Corpus
from medrag.embeddings import HashingBackend
from medrag.gate import AnswerabilityGate, compute_signals
from medrag.index import BM25Index, DenseIndex, SearchIndex
from medrag.pipeline import RAGPipeline
from medrag.retrieval import fuse_minmax, fuse_rrf, top_k

DOCS = [
    "عندي حب شباب في الوجه وحبوب حمراء",
    "أعاني من ألم شديد في المعدة بعد الأكل",
    "طفلي عمره سنتين وعنده حرارة وسعال",
    "حامل في الشهر الرابع وعندي نزيف بسيط",
    "أشعر بصداع مستمر ودوخة منذ أسبوع",
]


def build_tiny_index(cfg: AppConfig) -> SearchIndex:
    corpus = Corpus(
        doc_ids=[f"d{i}" for i in range(len(DOCS))],
        texts=list(DOCS),
        categories=["جلدية", "هضمي", "أطفال", "نساء", "عام"],
        norm_texts=[t for t in DOCS],
    )
    bm25 = BM25Index.build(corpus.norm_texts, cfg)
    vectors = HashingBackend(dim=512).encode(corpus.texts)
    return SearchIndex(corpus=corpus, bm25=bm25, dense=DenseIndex(vectors), manifest={})


class TestTopK(unittest.TestCase):
    def test_order(self):
        scores = np.array([0.1, 0.9, 0.5, 0.3], dtype=np.float32)
        indices, values = top_k(scores, 2)
        self.assertEqual(list(indices), [1, 2])
        self.assertAlmostEqual(float(values[0]), 0.9, places=5)

    def test_k_larger_than_corpus(self):
        indices, _ = top_k(np.array([1.0, 2.0], dtype=np.float32), 10)
        self.assertEqual(len(indices), 2)


class TestBM25Equivalence(unittest.TestCase):
    """The sparse postings scorer must return the same scores as rank_bm25."""

    def test_matches_rank_bm25(self):
        cfg = AppConfig()
        index = build_tiny_index(cfg)
        for text in DOCS:
            tokens = tokenize(text, cfg.text)
            fast = index.bm25.scores(tokens)
            reference = np.asarray(index.bm25.bm25.get_scores(tokens), dtype=np.float32)
            np.testing.assert_allclose(fast, reference, rtol=1e-5, atol=1e-5)

    def test_empty_query_scores_zero(self):
        index = build_tiny_index(AppConfig())
        self.assertEqual(float(np.max(index.bm25.scores([]))), 0.0)


class TestFusion(unittest.TestCase):
    def test_rrf_rewards_agreement(self):
        # Document 1 is second in both lists, document 0 is first in only one.
        list_a = np.array([1.0, 0.9, 0.0], dtype=np.float32)
        list_b = np.array([0.0, 0.9, 1.0], dtype=np.float32)
        fused = fuse_rrf([(list_a, 1.0), (list_b, 1.0)], depth=2, rrf_k=60)
        self.assertGreater(fused[1], fused[0])
        self.assertGreater(fused[1], fused[2])

    def test_rrf_matches_formula(self):
        list_a = np.array([1.0, 0.0], dtype=np.float32)
        fused = fuse_rrf([(list_a, 1.0)], depth=1, rrf_k=60)
        self.assertAlmostEqual(float(fused[0]), 1.0 / 61, places=6)

    def test_minmax_is_bounded(self):
        list_a = np.array([5.0, 1.0], dtype=np.float32)
        list_b = np.array([0.2, 0.1], dtype=np.float32)
        fused = fuse_minmax([(list_a, 1.0), (list_b, 1.0)])
        self.assertAlmostEqual(float(fused[0]), 2.0, places=5)


class TestGate(unittest.TestCase):
    def test_accepts_high_signals(self):
        gate = AnswerabilityGate(GateConfig(min_dense_similarity=0.5, min_lexical_score_per_token=1.0))
        signals = compute_signals(np.array([20.0]), np.array([0.8]), n_query_tokens=10)
        self.assertTrue(gate.decide(signals).answerable)

    def test_refuses_low_dense(self):
        gate = AnswerabilityGate(GateConfig(min_dense_similarity=0.5, min_lexical_score_per_token=1.0))
        signals = compute_signals(np.array([20.0]), np.array([0.1]), n_query_tokens=10)
        decision = gate.decide(signals)
        self.assertFalse(decision.answerable)
        self.assertEqual(decision.reason, "low_dense_similarity")

    def test_refuses_low_lexical(self):
        gate = AnswerabilityGate(GateConfig(min_dense_similarity=0.5, min_lexical_score_per_token=1.0))
        signals = compute_signals(np.array([2.0]), np.array([0.8]), n_query_tokens=10)
        decision = gate.decide(signals)
        self.assertFalse(decision.answerable)
        self.assertEqual(decision.reason, "low_lexical_overlap")

    def test_is_deterministic(self):
        gate = AnswerabilityGate(GateConfig())
        signals = compute_signals(np.array([5.0, 1.0]), np.array([0.3, 0.1]), n_query_tokens=5)
        first = gate.decide(signals)
        for _ in range(5):
            self.assertEqual(gate.decide(signals), first)


class TestPipeline(unittest.TestCase):
    def test_returns_citation_for_close_question(self):
        cfg = AppConfig()
        cfg.gate = GateConfig(min_dense_similarity=0.2, min_lexical_score_per_token=0.1)
        index = build_tiny_index(cfg)
        pipeline = RAGPipeline(index, cfg, backend=HashingBackend(dim=512))
        answer = pipeline.ask("أعاني من ألم في المعدة بعد الأكل", k=2)
        self.assertTrue(answer.answerable)
        self.assertEqual(answer.citations[0].doc_id, "d1")
        self.assertIn("d1", answer.format_text())

    def test_refuses_unrelated_question(self):
        cfg = AppConfig()
        cfg.gate = GateConfig(min_dense_similarity=0.99, min_lexical_score_per_token=99.0)
        index = build_tiny_index(cfg)
        pipeline = RAGPipeline(index, cfg, backend=HashingBackend(dim=512))
        answer = pipeline.ask("ما هو الطقس في طنطا بكرة؟", k=2)
        self.assertFalse(answer.answerable)
        self.assertIn("No answer", answer.text)


if __name__ == "__main__":
    unittest.main()
