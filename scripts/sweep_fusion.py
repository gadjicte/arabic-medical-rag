"""Sweep fusion strategies and weights over the held-out queries.

The eval harness reports one fixed configuration. This script answers the
question a reviewer will ask ("why equal weights?"): it encodes every query
once, then scores several BM25/dense weightings against the same labels and
writes results/fusion_sweep.json.

    python scripts/sweep_fusion.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from medrag.arabic import tokenize  # noqa: E402
from medrag.config import AppConfig  # noqa: E402
from medrag.embeddings import build_backend  # noqa: E402
from medrag.evaluate import MetricSet, _score_query  # noqa: E402
from medrag.index import load_index, load_queries, write_json  # noqa: E402
from medrag.retrieval import fuse_minmax, fuse_rrf, top_k  # noqa: E402

WEIGHTS = [0.5, 1.0, 1.5, 2.0, 3.0, 5.0]


def main() -> int:
    cfg = AppConfig()
    index = load_index(cfg)
    queries = load_queries(cfg)
    backend = build_backend(cfg.embedding)
    categories = index.corpus.categories
    variants = ["bm25", "dense"]
    variants += [f"rrf_bm25_{w}" for w in WEIGHTS]
    variants += [f"minmax_bm25_{w}" for w in WEIGHTS]
    metrics = {name: MetricSet() for name in variants}

    started = time.time()
    for start in range(0, len(queries), 128):
        chunk = queries[start : start + 128]
        vectors = backend.encode([q.text for q in chunk], batch_size=cfg.embedding.batch_size)
        block = np.asarray(index.dense.embeddings @ vectors.T, dtype=np.float32)
        for offset, query in enumerate(chunk):
            bm25_scores = index.bm25.scores(tokenize(query.text, cfg.text))
            dense_scores = block[:, offset]
            score_sets = {"bm25": bm25_scores, "dense": dense_scores}
            for weight in WEIGHTS:
                lists = [(bm25_scores, weight), (dense_scores, 1.0)]
                score_sets[f"rrf_bm25_{weight}"] = fuse_rrf(
                    lists, depth=cfg.retrieval.depth, rrf_k=cfg.retrieval.rrf_k
                )
                score_sets[f"minmax_bm25_{weight}"] = fuse_minmax(lists)
            for name, scores in score_sets.items():
                indices, _ = top_k(scores, 10)
                hit1, hit3, reciprocal = _score_query(indices, categories, query.category)
                metrics[name].add(hit1, hit3, reciprocal)
        print(f"  {min(start + 128, len(queries))}/{len(queries)}", flush=True)

    payload = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "corpus_size": len(index),
        "eval_queries": len(queries),
        "rrf_k": cfg.retrieval.rrf_k,
        "rrf_depth": cfg.retrieval.depth,
        "results": {name: metrics[name].to_dict() for name in variants},
        "elapsed_seconds": round(time.time() - started, 1),
    }
    write_json(cfg.paths.results_dir / "fusion_sweep.json", payload)
    header = f"{'variant':<20}{'hit@1':>8}{'hit@3':>8}{'MRR@10':>9}"
    print(header)
    print("-" * len(header))
    for name in variants:
        values = payload["results"][name]
        print(f"{name:<20}{values['hit@1']:>8.4f}{values['hit@3']:>8.4f}{values['mrr@10']:>9.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
