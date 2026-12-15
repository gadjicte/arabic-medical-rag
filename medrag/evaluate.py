"""Evaluation harness: hit@1, hit@3, MRR and a per-category breakdown.

What is measured
----------------
A held-out query is a consultation that was removed from the corpus. Its
category is the relevance label: a retrieved document counts as relevant when
it carries the same medical category as the query. That is the only relevance
signal this dataset supports, because it has no answer column and no
query-document relevance judgements.

The headline number is therefore **category agreement**, not answer accuracy.
The harness also reports a random baseline for the same metric and the rate at
which the top-1 hit is a near-duplicate of the query, so a reader can see how
much of the score comes from easy duplicates.
"""

from __future__ import annotations

import importlib.metadata as metadata
import json
import platform
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .arabic import jaccard, token_set, tokenize
from .config import AppConfig
from .data import EvalQuery, iter_jsonl
from .embeddings import build_backend
from .gate import AnswerabilityGate, compute_signals
from .index import SearchIndex, load_index, load_queries, write_json
from .retrieval import fuse_minmax, fuse_rrf, top_k

CONFIG_NAMES = ("bm25", "dense", "hybrid_rrf", "hybrid_minmax")
PRIMARY_CONFIG = "hybrid_rrf"
MRR_DEPTH = 10
NEAR_DUPLICATE_JACCARD = 0.8


@dataclass
class MetricSet:
    n: int = 0
    hit1: int = 0
    hit3: int = 0
    mrr_sum: float = 0.0

    def add(self, hit1: bool, hit3: bool, reciprocal_rank: float) -> None:
        self.n += 1
        self.hit1 += int(hit1)
        self.hit3 += int(hit3)
        self.mrr_sum += reciprocal_rank

    def to_dict(self) -> dict[str, float | int]:
        if self.n == 0:
            return {"n": 0, "hit@1": 0.0, "hit@3": 0.0, "mrr@10": 0.0}
        return {
            "n": self.n,
            "hit@1": round(self.hit1 / self.n, 4),
            "hit@3": round(self.hit3 / self.n, 4),
            "mrr@10": round(self.mrr_sum / self.n, 4),
        }


def _score_query(
    ranked_indices: Sequence[int],
    categories: Sequence[str],
    query_category: str,
) -> tuple[bool, bool, float]:
    hit1 = bool(len(ranked_indices) > 0 and categories[ranked_indices[0]] == query_category)
    hit3 = any(categories[i] == query_category for i in ranked_indices[:3])
    reciprocal = 0.0
    for rank, doc_idx in enumerate(ranked_indices[:MRR_DEPTH]):
        if categories[doc_idx] == query_category:
            reciprocal = 1.0 / (rank + 1)
            break
    return hit1, hit3, reciprocal


def _versions() -> dict[str, str]:
    packages = ["numpy", "pandas", "rank-bm25", "torch", "sentence-transformers", "transformers"]
    out: dict[str, str] = {}
    for name in packages:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = "not installed"
    return out


def _random_baseline(categories: Sequence[str]) -> float:
    _, counts = np.unique(np.asarray(categories), return_counts=True)
    probabilities = counts / counts.sum()
    return float(np.sum(probabilities**2))


def load_probes(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    return [row for row in iter_jsonl(path) if row.get("text")]


def evaluate(
    cfg: AppConfig,
    *,
    index: SearchIndex | None = None,
    queries: Sequence[EvalQuery] | None = None,
    log=print,
    chunk_size: int = 128,
) -> dict[str, Any]:
    started = time.time()
    index = index or load_index(cfg, log=log)
    queries = list(queries if queries is not None else load_queries(cfg))
    if not queries:
        raise ValueError("no evaluation queries; build the index first (`python -m medrag all`)")

    categories = index.corpus.categories
    backend = build_backend(cfg.embedding)
    gate = AnswerabilityGate(cfg.gate)

    metrics: dict[str, MetricSet] = {name: MetricSet() for name in CONFIG_NAMES}
    per_category: dict[str, MetricSet] = {}
    refusal_reasons: dict[str, int] = {}
    answered = 0
    near_duplicates = 0
    retrieval_seconds = 0.0

    log(f"evaluating {len(queries)} held-out queries over {len(index)} documents")
    for start in range(0, len(queries), chunk_size):
        chunk = queries[start : start + chunk_size]
        query_vectors = backend.encode([q.text for q in chunk], batch_size=cfg.embedding.batch_size)
        dense_block = np.asarray(index.dense.embeddings @ query_vectors.T, dtype=np.float32)

        for offset, query in enumerate(chunk):
            tick = time.perf_counter()
            bm25_scores = index.bm25.scores(tokenize(query.text, cfg.text))
            dense_scores = dense_block[:, offset]

            score_sets = {
                "bm25": bm25_scores,
                "dense": dense_scores,
                "hybrid_rrf": fuse_rrf(
                    [
                        (bm25_scores, cfg.retrieval.bm25_weight),
                        (dense_scores, cfg.retrieval.dense_weight),
                    ],
                    depth=cfg.retrieval.depth,
                    rrf_k=cfg.retrieval.rrf_k,
                ),
                "hybrid_minmax": fuse_minmax(
                    [
                        (bm25_scores, cfg.retrieval.bm25_weight),
                        (dense_scores, cfg.retrieval.dense_weight),
                    ]
                ),
            }
            for name, scores in score_sets.items():
                indices, _ = top_k(scores, MRR_DEPTH)
                hit1, hit3, reciprocal = _score_query(indices, categories, query.category)
                metrics[name].add(hit1, hit3, reciprocal)
                if name == PRIMARY_CONFIG:
                    per_category.setdefault(query.category, MetricSet()).add(
                        hit1, hit3, reciprocal
                    )
                    if indices.size and (
                        jaccard(
                            token_set(query.text, cfg.text),
                            token_set(index.corpus.texts[int(indices[0])], cfg.text),
                        )
                        >= NEAR_DUPLICATE_JACCARD
                    ):
                        near_duplicates += 1

            signals = compute_signals(bm25_scores, dense_scores, len(tokenize(query.text, cfg.text)))
            decision = gate.decide(signals)
            answered += int(decision.answerable)
            refusal_reasons[decision.reason] = refusal_reasons.get(decision.reason, 0) + 1
            retrieval_seconds += time.perf_counter() - tick

        log(f"  scored {min(start + chunk_size, len(queries))}/{len(queries)}")

    probes = load_probes(cfg.paths.probes_path)
    probe_refusals = 0
    probe_reasons: dict[str, int] = {}
    for probe in probes:
        vector = backend.encode([probe["text"]], batch_size=1)[0]
        dense_scores = index.dense.scores(vector)
        bm25_scores = index.bm25.scores(tokenize(probe["text"], cfg.text))
        signals = compute_signals(bm25_scores, dense_scores, len(tokenize(probe["text"], cfg.text)))
        decision = gate.decide(signals)
        probe_refusals += int(not decision.answerable)
        probe_reasons[decision.reason] = probe_reasons.get(decision.reason, 0) + 1

    elapsed = time.time() - started
    return {
        "metadata": {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "corpus_size": len(index),
            "eval_queries": len(queries),
            "dataset_url": cfg.data.dataset_url,
            "corpus_fingerprint": index.manifest.get("corpus_fingerprint"),
            "embedding_backend": cfg.embedding.backend,
            "embedding_model": cfg.embedding.model_name,
            "embedding_dim": index.dense.dim,
            "max_seq_length": cfg.embedding.max_seq_length,
            "rrf_k": cfg.retrieval.rrf_k,
            "rrf_depth": cfg.retrieval.depth,
            "fusion_weights": {
                "bm25": cfg.retrieval.bm25_weight,
                "dense": cfg.retrieval.dense_weight,
            },
            "bm25_k1": cfg.retrieval.bm25_k1,
            "bm25_b": cfg.retrieval.bm25_b,
            "text_config": dict(cfg.text.__dict__),
            "seed": cfg.data.seed,
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "versions": _versions(),
            "elapsed_seconds": round(elapsed, 1),
        },
        "relevance_definition": (
            "A retrieved document is relevant when its Category equals the held-out query's "
            "Category. No answer text is involved: the dataset has no answer column."
        ),
        "primary_config": PRIMARY_CONFIG,
        "configs": {name: metrics[name].to_dict() for name in CONFIG_NAMES},
        "per_category": [
            {"category": category, **bucket.to_dict()}
            for category, bucket in sorted(per_category.items(), key=lambda item: -item[1].n)
        ],
        "gate": {
            "thresholds": gate.to_dict(),
            "in_domain_answer_rate": round(answered / max(1, len(queries)), 4),
            "in_domain_refusal_reasons": refusal_reasons,
            "out_of_domain_probes": len(probes),
            "out_of_domain_refusal_rate": (
                round(probe_refusals / len(probes), 4) if probes else None
            ),
            "out_of_domain_reasons": probe_reasons,
        },
        "diagnostics": {
            "near_duplicate_top1_rate": round(near_duplicates / max(1, len(queries)), 4),
            "near_duplicate_definition": (
                f"token Jaccard >= {NEAR_DUPLICATE_JACCARD} between the query and its top-1 hit"
            ),
            "random_baseline_hit@1": round(_random_baseline(categories), 4),
            "mean_retrieval_ms": round(1000.0 * retrieval_seconds / max(1, len(queries)), 2),
        },
    }


def save_results(results: dict[str, Any], path: Path) -> Path:
    write_json(path, results)
    return path


def format_table(results: dict[str, Any]) -> str:
    header = f"{'config':<16}{'hit@1':>8}{'hit@3':>8}{'MRR@10':>9}"
    lines = [header, "-" * len(header)]
    for name, values in results["configs"].items():
        lines.append(
            f"{name:<16}{values['hit@1']:>8.4f}{values['hit@3']:>8.4f}{values['mrr@10']:>9.4f}"
        )
    return "\n".join(lines)
