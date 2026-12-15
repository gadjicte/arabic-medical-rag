"""Index construction: BM25 (lexical) and dense embeddings (semantic).

Both indexes are built from the same normalised corpus and persisted under the
cache directory so that later runs only load them. The dense build is
resumable: an interrupted encoding run continues where it stopped instead of
starting over, which matters on a CPU-only machine where 47k short texts take a
few minutes.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from rank_bm25 import BM25Okapi

from .arabic import tokenize_many
from .config import AppConfig
from .data import Corpus, EvalQuery, read_queries, write_queries
from .embeddings import EmbeddingBackend, build_backend

CORPUS_FILE = "corpus.jsonl"
QUERIES_FILE = "queries.jsonl"
MANIFEST_FILE = "manifest.json"
EMBEDDINGS_FILE = "embeddings.npy"
PARTIAL_FILE = "embeddings.partial.npy"
PARTIAL_STATE = "embeddings.partial.json"


@dataclass
class BM25Index:
    """BM25 over the project tokenizer.

    The index is built with rank_bm25 (which owns the IDF table and the
    document-length statistics). Scoring uses a sparse postings list instead of
    rank_bm25's ``get_scores``: that method rebuilds a full corpus-length array
    for every query token, which costs ~0.2 s per query on 46k documents. The
    sparse version touches only the documents that contain the token and
    reproduces the same formula, so the scores are identical (checked in
    tests/test_retrieval.py).
    """

    bm25: BM25Okapi
    tokenized_corpus: list[list[str]]
    postings: dict[str, tuple[np.ndarray, np.ndarray]]
    doc_len: np.ndarray
    avgdl: float
    k1: float
    b: float

    @classmethod
    def build(cls, norm_texts: Sequence[str], cfg: AppConfig) -> "BM25Index":
        tokenized = tokenize_many(norm_texts, cfg.text)
        tokenized = [tokens if tokens else ["_"] for tokens in tokenized]
        k1 = cfg.retrieval.bm25_k1
        b = cfg.retrieval.bm25_b
        bm25 = BM25Okapi(tokenized, k1=k1, b=b)
        accumulator: dict[str, dict[int, int]] = {}
        for doc_idx, tokens in enumerate(tokenized):
            for token in tokens:
                bucket = accumulator.get(token)
                if bucket is None:
                    accumulator[token] = {doc_idx: 1}
                else:
                    bucket[doc_idx] = bucket.get(doc_idx, 0) + 1
        postings: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for token, counts in accumulator.items():
            docs = np.fromiter(counts.keys(), dtype=np.int64, count=len(counts))
            freqs = np.fromiter(counts.values(), dtype=np.float32, count=len(counts))
            postings[token] = (docs, freqs)
        doc_len = np.asarray([len(tokens) for tokens in tokenized], dtype=np.float32)
        return cls(
            bm25=bm25,
            tokenized_corpus=tokenized,
            postings=postings,
            doc_len=doc_len,
            avgdl=float(bm25.avgdl),
            k1=k1,
            b=b,
        )

    def scores(self, tokens: Sequence[str]) -> np.ndarray:
        """BM25 scores for one query, same values as BM25Okapi.get_scores."""
        scores = np.zeros(len(self.doc_len), dtype=np.float32)
        if not tokens:
            return scores
        for token in tokens:
            posting = self.postings.get(token)
            if posting is None:
                continue
            idf = float(self.bm25.idf.get(token, 0.0))
            if idf == 0.0:
                continue
            docs, freqs = posting
            denominator = freqs + self.k1 * (
                1.0 - self.b + self.b * (self.doc_len[docs] / self.avgdl)
            )
            scores[docs] += idf * freqs * (self.k1 + 1.0) / denominator
        return scores

    def __len__(self) -> int:
        return int(self.bm25.corpus_size)


@dataclass
class DenseIndex:
    """Cosine search over a normalised embedding matrix."""

    embeddings: np.ndarray  # (n_docs, dim), rows are unit vectors

    @property
    def dim(self) -> int:
        return int(self.embeddings.shape[1])

    def __len__(self) -> int:
        return int(self.embeddings.shape[0])

    def scores(self, query_vector: np.ndarray) -> np.ndarray:
        vector = np.asarray(query_vector, dtype=np.float32).reshape(-1)
        return np.asarray(self.embeddings @ vector, dtype=np.float32)


@dataclass
class SearchIndex:
    corpus: Corpus
    bm25: BM25Index
    dense: DenseIndex
    manifest: dict[str, Any]

    def __len__(self) -> int:
        return len(self.corpus)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def embedding_cache_key(cfg: AppConfig, corpus: Corpus) -> dict[str, Any]:
    return {
        "backend": cfg.embedding.backend,
        "model_name": cfg.embedding.model_name,
        "max_seq_length": cfg.embedding.max_seq_length,
        "hashing_dim": cfg.embedding.hashing_dim,
        "corpus_fingerprint": corpus.fingerprint(),
        "corpus_size": len(corpus),
    }


def _partial_matches(state_path: Path, key: dict[str, Any]) -> bool:
    if not state_path.exists():
        return False
    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return False
    return all(state.get(k) == v for k, v in key.items()) and int(state.get("rows_done", 0)) > 0


def encode_corpus(
    backend: EmbeddingBackend,
    texts: Sequence[str],
    index_dir: Path,
    *,
    key: dict[str, Any],
    batch_size: int = 32,
    log=print,
    max_seconds: float | None = None,
) -> np.ndarray:
    """Encode `texts`, resuming from a matching partial cache when one exists.

    ``max_seconds`` stops the loop cleanly after the given wall-clock budget and
    leaves the partial cache in place; the next call continues from there. The
    default (``None``) runs to completion in one go.
    """
    index_dir.mkdir(parents=True, exist_ok=True)
    final_path = index_dir / EMBEDDINGS_FILE
    partial_path = index_dir / PARTIAL_FILE
    state_path = index_dir / PARTIAL_STATE

    if final_path.exists() and (index_dir / MANIFEST_FILE).exists():
        manifest = json.loads((index_dir / MANIFEST_FILE).read_text(encoding="utf-8"))
        if all(manifest.get(k) == v for k, v in key.items()):
            log(f"dense embeddings already built: {final_path}")
            return np.load(final_path, mmap_mode="r")

    total = len(texts)
    if _partial_matches(state_path, key) and partial_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        rows_done = int(state["rows_done"])
        matrix = np.lib.format.open_memmap(partial_path, mode="r+")
        if matrix.shape[0] != total:
            raise ValueError(
                f"partial embedding cache has {matrix.shape[0]} rows but the corpus has {total}; "
                "delete the cache directory and rebuild"
            )
        log(f"resuming embedding build at row {rows_done}/{total}")
    else:
        probe = backend.encode([texts[0]], batch_size=1)
        dim = int(probe.shape[1])
        matrix = np.lib.format.open_memmap(
            partial_path, mode="w+", dtype=np.float32, shape=(total, dim)
        )
        matrix[0:1] = probe
        rows_done = 1
        write_json(state_path, {**key, "rows_done": rows_done, "dim": dim})
        log(f"building dense embeddings: {total} documents, dim={dim}")

    started = time.time()
    first_row = rows_done
    batch = max(1, batch_size)
    batches_since_checkpoint = 0
    while rows_done < total:
        end = min(total, rows_done + batch)
        matrix[rows_done:end] = backend.encode(texts[rows_done:end], batch_size=batch)
        rows_done = end
        batches_since_checkpoint += 1
        # Flush and checkpoint every 10 batches: msync on every batch is slow on a
        # CPU-only machine and buys nothing, since the page cache holds the writes.
        if batches_since_checkpoint >= 10 or rows_done >= total:
            matrix.flush()
            write_json(state_path, {**key, "rows_done": rows_done, "dim": int(matrix.shape[1])})
            batches_since_checkpoint = 0
            elapsed = max(1e-6, time.time() - started)
            rate = (rows_done - first_row) / elapsed
            remaining = (total - rows_done) / rate if rate > 0 else 0.0
            log(
                f"  encoded {rows_done}/{total} ({100.0 * rows_done / total:5.1f}%) "
                f"{rate:6.1f} docs/s eta {remaining / 60:5.1f} min"
            )
        if max_seconds is not None and time.time() - started > max_seconds:
            matrix.flush()
            write_json(state_path, {**key, "rows_done": rows_done, "dim": int(matrix.shape[1])})
            log(f"stopping early after {time.time() - started:.0f}s; rerun the same command to resume")
            return np.asarray(matrix)

    del matrix
    partial_path.replace(final_path)
    if state_path.exists():
        state_path.unlink()
    manifest_path = index_dir / MANIFEST_FILE
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    manifest.update({**key, "dim": int(np.load(final_path, mmap_mode="r").shape[1])})
    write_json(manifest_path, manifest)
    log(f"dense embeddings written to {final_path}")
    return np.load(final_path, mmap_mode="r")


def build_index(
    cfg: AppConfig,
    *,
    corpus: Corpus,
    queries: Sequence[EvalQuery] | None = None,
    log=print,
    max_seconds: float | None = None,
    backend: EmbeddingBackend | None = None,
) -> SearchIndex:
    """Build both indexes and persist them under ``cfg.paths.index_dir``."""
    index_dir = cfg.paths.index_dir
    index_dir.mkdir(parents=True, exist_ok=True)
    corpus.to_jsonl(index_dir / CORPUS_FILE)
    if queries is not None:
        write_queries(queries, index_dir / QUERIES_FILE)

    log("tokenising corpus for BM25")
    bm25 = BM25Index.build(corpus.norm_texts, cfg)

    backend = backend or build_backend(cfg.embedding)
    key = embedding_cache_key(cfg, corpus)
    matrix = encode_corpus(
        backend,
        corpus.texts,
        index_dir,
        key=key,
        batch_size=cfg.embedding.batch_size,
        log=log,
        max_seconds=max_seconds,
    )
    dense = DenseIndex(embeddings=matrix)

    manifest_path = index_dir / MANIFEST_FILE
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    manifest.update(
        {
            "backend": cfg.embedding.backend,
            "model_name": cfg.embedding.model_name,
            "dim": dense.dim,
            "corpus_size": len(corpus),
            "corpus_fingerprint": corpus.fingerprint(),
            "bm25_k1": cfg.retrieval.bm25_k1,
            "bm25_b": cfg.retrieval.bm25_b,
            "text": cfg.text.__dict__,
        }
    )
    write_json(manifest_path, manifest)
    return SearchIndex(corpus=corpus, bm25=bm25, dense=dense, manifest=manifest)


def index_is_complete(cfg: AppConfig) -> bool:
    index_dir = cfg.paths.index_dir
    return (
        (index_dir / EMBEDDINGS_FILE).exists()
        and (index_dir / CORPUS_FILE).exists()
        and (index_dir / MANIFEST_FILE).exists()
    )


def load_index(cfg: AppConfig, *, log=print) -> SearchIndex:
    """Load a previously built index, rebuilding the (cheap) BM25 side."""
    index_dir = cfg.paths.index_dir
    if not index_is_complete(cfg):
        raise FileNotFoundError(
            f"no built index in {index_dir}. Run `python -m medrag build` (or `python -m medrag all`) first."
        )
    corpus = Corpus.from_jsonl(index_dir / CORPUS_FILE)
    manifest = json.loads((index_dir / MANIFEST_FILE).read_text(encoding="utf-8"))
    expected = embedding_cache_key(cfg, corpus)
    for field_name in ("backend", "model_name", "max_seq_length", "hashing_dim"):
        if manifest.get(field_name) != expected[field_name]:
            raise ValueError(
                f"index was built with {field_name}={manifest.get(field_name)!r} but the config asks "
                f"for {expected[field_name]!r}. Rebuild with `python -m medrag build --force`."
            )
    log(f"loading index: {len(corpus)} documents, dim={manifest.get('dim')}")
    bm25 = BM25Index.build(corpus.norm_texts, cfg)
    matrix = np.load(index_dir / EMBEDDINGS_FILE, mmap_mode="r")
    return SearchIndex(
        corpus=corpus,
        bm25=bm25,
        dense=DenseIndex(embeddings=matrix),
        manifest=manifest,
    )


def load_queries(cfg: AppConfig) -> list[EvalQuery]:
    return read_queries(cfg.paths.index_dir / QUERIES_FILE)
