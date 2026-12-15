"""Retrieval: BM25, dense, and reciprocal rank fusion.

`fuse_rrf` implements reciprocal rank fusion as described in Cormack et al.
(2009): each retriever contributes ``weight / (k + rank)`` for every document
in its own top-`depth` list, and the contributions are summed. RRF only uses
ranks, so BM25 scores (unbounded, corpus dependent) and cosine similarities
(bounded in [-1, 1]) never have to be put on a common scale.

`fuse_minmax` is kept because it is the obvious alternative and it was measured
against RRF; see the README section on what was tried.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .arabic import tokenize
from .config import AppConfig
from .embeddings import EmbeddingBackend, build_backend
from .index import SearchIndex


@dataclass(frozen=True)
class Hit:
    doc_idx: int
    doc_id: str
    category: str
    score: float
    rank: int


def top_k(scores: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (indices, scores) of the k highest scores, best first."""
    total = int(scores.shape[0])
    if k <= 0 or total == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
    k = min(k, total)
    if k < total:
        candidates = np.argpartition(-scores, k - 1)[:k]
    else:
        candidates = np.arange(total)
    order = np.argsort(-scores[candidates], kind="stable")
    indices = candidates[order]
    return indices.astype(np.int64), np.asarray(scores[indices], dtype=np.float32)


def fuse_rrf(
    score_lists: Sequence[tuple[np.ndarray, float]],
    *,
    depth: int,
    rrf_k: int = 60,
    n_docs: int | None = None,
) -> np.ndarray:
    """Reciprocal rank fusion of several full score arrays."""
    if n_docs is None:
        n_docs = int(max(array.shape[0] for array, _ in score_lists))
    fused = np.zeros(n_docs, dtype=np.float32)
    for scores, weight in score_lists:
        if weight == 0.0:
            continue
        indices, _ = top_k(scores, depth)
        for rank, doc_idx in enumerate(indices):
            fused[int(doc_idx)] += weight / float(rrf_k + rank + 1)
    return fused


def fuse_minmax(
    score_lists: Sequence[tuple[np.ndarray, float]],
    *,
    n_docs: int | None = None,
) -> np.ndarray:
    """Min-max normalise every list over the whole corpus, then weighted sum."""
    if n_docs is None:
        n_docs = int(max(array.shape[0] for array, _ in score_lists))
    fused = np.zeros(n_docs, dtype=np.float32)
    for scores, weight in score_lists:
        if weight == 0.0:
            continue
        low = float(np.min(scores))
        high = float(np.max(scores))
        span = high - low
        if span <= 0:
            continue
        fused += weight * ((scores - low) / span).astype(np.float32)
    return fused


def hits_from_scores(index: SearchIndex, scores: np.ndarray, k: int) -> list[Hit]:
    indices, values = top_k(scores, k)
    return [
        Hit(
            doc_idx=int(doc_idx),
            doc_id=index.corpus.doc_ids[int(doc_idx)],
            category=index.corpus.categories[int(doc_idx)],
            score=float(value),
            rank=rank,
        )
        for rank, (doc_idx, value) in enumerate(zip(indices, values))
    ]


class BM25Retriever:
    name = "bm25"

    def __init__(self, index: SearchIndex, cfg: AppConfig):
        self.index = index
        self.cfg = cfg

    def scores(self, query: str) -> np.ndarray:
        return self.index.bm25.scores(tokenize(query, self.cfg.text))

    def search(self, query: str, k: int = 10) -> list[Hit]:
        return hits_from_scores(self.index, self.scores(query), k)


class DenseRetriever:
    name = "dense"

    def __init__(self, index: SearchIndex, cfg: AppConfig, backend: EmbeddingBackend | None = None):
        self.index = index
        self.cfg = cfg
        self.backend = backend or build_backend(cfg.embedding)

    def embed(self, queries: Sequence[str]) -> np.ndarray:
        return self.backend.encode(list(queries), batch_size=self.cfg.embedding.batch_size)

    def scores(self, query: str) -> np.ndarray:
        return self.index.dense.scores(self.embed([query])[0])

    def search(self, query: str, k: int = 10) -> list[Hit]:
        return hits_from_scores(self.index, self.scores(query), k)


class HybridRetriever:
    """BM25 + dense, merged with RRF (default) or min-max fusion."""

    def __init__(
        self,
        index: SearchIndex,
        cfg: AppConfig,
        *,
        fusion: str = "rrf",
        bm25_weight: float | None = None,
        dense_weight: float | None = None,
        backend: EmbeddingBackend | None = None,
    ):
        self.index = index
        self.cfg = cfg
        self.fusion = fusion
        self.bm25_weight = cfg.retrieval.bm25_weight if bm25_weight is None else bm25_weight
        self.dense_weight = cfg.retrieval.dense_weight if dense_weight is None else dense_weight
        self.bm25 = BM25Retriever(index, cfg)
        self.dense = DenseRetriever(index, cfg, backend=backend)
        self.name = f"hybrid-{fusion}"

    def fuse(self, bm25_scores: np.ndarray, dense_scores: np.ndarray) -> np.ndarray:
        lists = [(bm25_scores, self.bm25_weight), (dense_scores, self.dense_weight)]
        if self.fusion == "rrf":
            return fuse_rrf(lists, depth=self.cfg.retrieval.depth, rrf_k=self.cfg.retrieval.rrf_k)
        if self.fusion == "minmax":
            return fuse_minmax(lists)
        raise ValueError(f"unknown fusion {self.fusion!r}; expected 'rrf' or 'minmax'")

    def search(self, query: str, k: int = 10) -> list[Hit]:
        fused = self.fuse(self.bm25.scores(query), self.dense.scores(query))
        return hits_from_scores(self.index, fused, k)
