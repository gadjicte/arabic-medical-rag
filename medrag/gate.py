"""Deterministic answerability gate.

The gate refuses to answer when the corpus does not contain anything close
enough to the question. It is deterministic: two absolute thresholds, no
sampling, no model, no randomness.

Two signals are used, both of which are comparable across queries:

* ``dense_top1``: cosine similarity of the best dense hit. Bounded in [-1, 1]
  and independent of corpus size.
* ``lexical_top1_per_token``: the best BM25 score divided by the number of query
  tokens. Raw BM25 grows with query length, so the per-token value is the
  comparable form.

A question is answered only when both signals clear their thresholds. The
defaults in ``GateConfig`` come from ``python -m medrag calibrate``; see
results/gate_calibration.json.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .config import GateConfig


@dataclass(frozen=True)
class GateSignals:
    dense_top1: float
    lexical_top1: float
    lexical_top1_per_token: float
    n_query_tokens: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "dense_top1": round(self.dense_top1, 4),
            "lexical_top1": round(self.lexical_top1, 4),
            "lexical_top1_per_token": round(self.lexical_top1_per_token, 4),
            "n_query_tokens": self.n_query_tokens,
        }


@dataclass(frozen=True)
class GateDecision:
    answerable: bool
    reason: str
    signals: GateSignals

    def to_dict(self) -> dict[str, Any]:
        return {
            "answerable": self.answerable,
            "reason": self.reason,
            "signals": self.signals.to_dict(),
        }


def compute_signals(
    bm25_scores: np.ndarray, dense_scores: np.ndarray, n_query_tokens: int
) -> GateSignals:
    lexical_top1 = float(np.max(bm25_scores)) if bm25_scores.size else 0.0
    dense_top1 = float(np.max(dense_scores)) if dense_scores.size else -1.0
    per_token = lexical_top1 / max(1, n_query_tokens)
    return GateSignals(
        dense_top1=dense_top1,
        lexical_top1=lexical_top1,
        lexical_top1_per_token=per_token,
        n_query_tokens=n_query_tokens,
    )


class AnswerabilityGate:
    def __init__(self, cfg: GateConfig):
        self.cfg = cfg

    def decide(self, signals: GateSignals) -> GateDecision:
        if signals.dense_top1 < self.cfg.min_dense_similarity:
            return GateDecision(False, "low_dense_similarity", signals)
        if signals.lexical_top1_per_token < self.cfg.min_lexical_score_per_token:
            return GateDecision(False, "low_lexical_overlap", signals)
        return GateDecision(True, "accepted", signals)

    def to_dict(self) -> dict[str, float]:
        return {
            "min_dense_similarity": self.cfg.min_dense_similarity,
            "min_lexical_score_per_token": self.cfg.min_lexical_score_per_token,
        }
