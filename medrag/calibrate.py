"""Gate calibration: choose the two thresholds from data, not by hand.

The sweep needs labelled positives and negatives:

* positives: the held-out queries, which are known to have a close match in the
  corpus (their category is represented, and they come from the same
  distribution);
* negatives: the hand-written out-of-domain probes in
  ``probes/out_of_domain.jsonl``, which the corpus should not answer.

The chosen operating point maximises out-of-domain rejection subject to keeping
at least ``min_in_domain_answer_rate`` of the in-domain questions answerable.
"""

from __future__ import annotations

import time
from typing import Any, Sequence

import numpy as np

from .arabic import tokenize
from .config import AppConfig
from .data import EvalQuery
from .embeddings import build_backend
from .evaluate import load_probes
from .gate import compute_signals
from .index import SearchIndex, load_index, load_queries, write_json

DENSE_GRID = np.round(np.arange(0.30, 0.91, 0.02), 2)
LEXICAL_GRID = np.round(np.arange(0.0, 3.01, 0.05), 2)


def _signals(index: SearchIndex, cfg: AppConfig, backend, texts: Sequence[str]) -> np.ndarray:
    rows: list[tuple[float, float]] = []
    for start in range(0, len(texts), 64):
        chunk = list(texts[start : start + 64])
        vectors = backend.encode(chunk, batch_size=cfg.embedding.batch_size)
        block = np.asarray(index.dense.embeddings @ vectors.T, dtype=np.float32)
        for offset, text in enumerate(chunk):
            dense_scores = block[:, offset]
            bm25_scores = index.bm25.scores(tokenize(text, cfg.text))
            signals = compute_signals(bm25_scores, dense_scores, len(tokenize(text, cfg.text)))
            rows.append((signals.dense_top1, signals.lexical_top1_per_token))
    return np.asarray(rows, dtype=np.float32)


def calibrate(
    cfg: AppConfig,
    *,
    index: SearchIndex | None = None,
    queries: Sequence[EvalQuery] | None = None,
    min_in_domain_answer_rate: float = 0.95,
    log=print,
) -> dict[str, Any]:
    started = time.time()
    index = index or load_index(cfg, log=log)
    queries = list(queries if queries is not None else load_queries(cfg))
    probes = load_probes(cfg.paths.probes_path)
    if not probes:
        raise FileNotFoundError(f"no out-of-domain probes at {cfg.paths.probes_path}")

    backend = build_backend(cfg.embedding)
    log(f"scoring {len(queries)} in-domain and {len(probes)} out-of-domain questions")
    positive = _signals(index, cfg, backend, [q.text for q in queries])
    negative = _signals(index, cfg, backend, [p["text"] for p in probes])

    best: dict[str, Any] | None = None
    for dense_tau in DENSE_GRID:
        for lexical_tau in LEXICAL_GRID:
            accept_pos = float(
                np.mean((positive[:, 0] >= dense_tau) & (positive[:, 1] >= lexical_tau))
            )
            if accept_pos < min_in_domain_answer_rate:
                continue
            reject_neg = float(
                np.mean(~((negative[:, 0] >= dense_tau) & (negative[:, 1] >= lexical_tau)))
            )
            key = (round(reject_neg, 4), round(accept_pos, 4), -float(dense_tau))
            if best is None or key > best["_key"]:
                best = {
                    "_key": key,
                    "min_dense_similarity": float(dense_tau),
                    "min_lexical_score_per_token": float(lexical_tau),
                    "in_domain_answer_rate": round(accept_pos, 4),
                    "out_of_domain_refusal_rate": round(reject_neg, 4),
                }
    if best is None:
        raise RuntimeError(
            f"no threshold pair keeps {min_in_domain_answer_rate:.0%} of in-domain questions answerable"
        )
    best.pop("_key")

    operating_points = []
    for dense_tau in (0.40, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80):
        for lexical_tau in (0.0, 0.8, 1.2, 1.6, 2.0, 2.4):
            accept_pos = float(
                np.mean((positive[:, 0] >= dense_tau) & (positive[:, 1] >= lexical_tau))
            )
            reject_neg = float(
                np.mean(~((negative[:, 0] >= dense_tau) & (negative[:, 1] >= lexical_tau)))
            )
            operating_points.append(
                {
                    "min_dense_similarity": dense_tau,
                    "min_lexical_score_per_token": lexical_tau,
                    "in_domain_answer_rate": round(accept_pos, 4),
                    "out_of_domain_refusal_rate": round(reject_neg, 4),
                }
            )

    payload = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "corpus_size": len(index),
        "in_domain_questions": len(queries),
        "out_of_domain_questions": len(probes),
        "min_in_domain_answer_rate": min_in_domain_answer_rate,
        "chosen": best,
        "in_domain_signal_summary": {
            "dense_top1_p05": round(float(np.percentile(positive[:, 0], 5)), 4),
            "dense_top1_median": round(float(np.median(positive[:, 0])), 4),
            "lexical_per_token_p05": round(float(np.percentile(positive[:, 1], 5)), 4),
            "lexical_per_token_median": round(float(np.median(positive[:, 1])), 4),
        },
        "out_of_domain_signal_summary": {
            "dense_top1_p50": round(float(np.percentile(negative[:, 0], 50)), 4),
            "dense_top1_p95": round(float(np.percentile(negative[:, 0], 95)), 4),
            "lexical_per_token_p50": round(float(np.percentile(negative[:, 1], 50)), 4),
            "lexical_per_token_p95": round(float(np.percentile(negative[:, 1], 95)), 4),
        },
        "operating_points": operating_points,
        "elapsed_seconds": round(time.time() - started, 1),
    }
    write_json(cfg.paths.gate_json, payload)
    log(
        "chosen thresholds: dense>={min_dense_similarity} lexical_per_token>={min_lexical_score_per_token} "
        "(in-domain answer rate {in_domain_answer_rate}, out-of-domain refusal rate {out_of_domain_refusal_rate})".format(
            **best
        )
    )
    return payload
