"""Dataset download, cleaning, deduplication and the held-out split.

The dataset ships two columns, `Question` and `Category`. There is no answer
column in the dataset, so a record's consultation text is the retrievable
document and its category is the label used to judge whether a retrieved
document is relevant.
"""

from __future__ import annotations

import hashlib
import json
import random
import shutil
import urllib.request
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Sequence

import pandas as pd

from .arabic import normalize
from .config import AppConfig, DataConfig

USER_AGENT = "arabic-medical-rag/1.0 (+https://github.com/; contact: local user)"


@dataclass(frozen=True)
class Record:
    doc_id: str
    text: str
    category: str
    norm_text: str


@dataclass
class Corpus:
    """The indexed side of the split: documents that can be retrieved."""

    doc_ids: list[str]
    texts: list[str]
    categories: list[str]
    norm_texts: list[str]

    def __len__(self) -> int:
        return len(self.doc_ids)

    def category_counts(self) -> Counter:
        return Counter(self.categories)

    def to_jsonl(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as fh:
            for doc_id, text, category, norm in zip(
                self.doc_ids, self.texts, self.categories, self.norm_texts
            ):
                fh.write(
                    json.dumps(
                        {"doc_id": doc_id, "text": text, "category": category, "norm_text": norm},
                        ensure_ascii=False,
                    )
                    + "\n"
                )

    @classmethod
    def from_jsonl(cls, path: Path) -> "Corpus":
        doc_ids, texts, categories, norms = [], [], [], []
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                row = json.loads(line)
                doc_ids.append(row["doc_id"])
                texts.append(row["text"])
                categories.append(row["category"])
                norms.append(row["norm_text"])
        return cls(doc_ids, texts, categories, norms)

    def fingerprint(self) -> str:
        digest = hashlib.blake2b(digest_size=16)
        for doc_id, text in zip(self.doc_ids, self.texts):
            digest.update(doc_id.encode("utf-8"))
            digest.update(b"\x00")
            digest.update(text.encode("utf-8"))
            digest.update(b"\x01")
        return digest.hexdigest()


@dataclass(frozen=True)
class EvalQuery:
    doc_id: str
    text: str
    category: str
    norm_text: str

    def to_json(self) -> dict[str, str]:
        return {
            "doc_id": self.doc_id,
            "text": self.text,
            "category": self.category,
            "norm_text": self.norm_text,
        }


@dataclass
class PreparedData:
    corpus: Corpus
    queries: list[EvalQuery]
    stats: dict[str, Any]


def download_dataset(dest: Path, *, url: str, force: bool = False, log=print) -> Path:
    """Download the dataset CSV to `dest` unless it is already there."""
    if dest.exists() and dest.stat().st_size > 0 and not force:
        log(f"dataset already present: {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_suffix(dest.suffix + ".part")
    log(f"downloading {url}")
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=120) as response, partial.open("wb") as fh:
        shutil.copyfileobj(response, fh)
    partial.replace(dest)
    log(f"saved {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
    return dest


def load_records(csv_path: Path, cfg: DataConfig | None = None) -> list[Record]:
    """Read the CSV, drop unusable rows and deduplicate on normalised text."""
    cfg = cfg or DataConfig()
    frame = pd.read_csv(csv_path)
    required = {"Question", "Category"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{csv_path} is missing expected columns: {sorted(missing)}")

    records: list[Record] = []
    seen: set[str] = set()
    dropped_short = 0
    dropped_duplicate = 0
    for row_index, row in frame.iterrows():
        text = row["Question"]
        category = row["Category"]
        if not isinstance(text, str) or not isinstance(category, str):
            dropped_short += 1
            continue
        text = " ".join(text.split())
        category = category.strip()
        if len(text) < cfg.min_chars or not category:
            dropped_short += 1
            continue
        norm = normalize(text)
        if not norm:
            dropped_short += 1
            continue
        if cfg.deduplicate and norm in seen:
            dropped_duplicate += 1
            continue
        seen.add(norm)
        records.append(
            Record(doc_id=f"q{int(row_index):06d}", text=text, category=category, norm_text=norm)
        )
    load_records.last_stats = {  # type: ignore[attr-defined]
        "rows_in_file": int(len(frame)),
        "dropped_short_or_invalid": dropped_short,
        "dropped_duplicate": dropped_duplicate,
        "kept": len(records),
    }
    return records


def split_heldout(
    records: Sequence[Record],
    *,
    n_queries: int,
    seed: int,
) -> tuple[Corpus, list[EvalQuery], dict[str, int]]:
    """Carve a category-stratified query set out of the records.

    Every query is removed from the corpus, so no query can retrieve itself.
    Allocation is proportional to category size with at least one query per
    category that has two or more records.
    """
    by_category: dict[str, list[Record]] = {}
    for record in records:
        by_category.setdefault(record.category, []).append(record)

    total = len(records)
    if n_queries >= total:
        raise ValueError(f"n_queries={n_queries} must be smaller than the corpus ({total})")

    allocation: dict[str, int] = {}
    for category, items in by_category.items():
        if len(items) < 2:
            allocation[category] = 0
            continue
        share = round(n_queries * len(items) / total)
        allocation[category] = max(1, min(share, len(items) - 1))

    def allocated() -> int:
        return sum(allocation.values())

    # Trim or grow the allocation until it matches n_queries exactly.
    while allocated() > n_queries:
        category = max(allocation, key=lambda c: (allocation[c], len(by_category[c])))
        if allocation[category] == 0:
            break
        allocation[category] -= 1
    while allocated() < n_queries:
        candidates = [c for c in by_category if allocation[c] < len(by_category[c]) - 1]
        if not candidates:
            break
        category = max(candidates, key=lambda c: len(by_category[c]) - allocation[c])
        allocation[category] += 1

    rng = random.Random(seed)
    queries: list[EvalQuery] = []
    query_ids: set[str] = set()
    for category in sorted(by_category):
        take = allocation[category]
        if take <= 0:
            continue
        items = list(by_category[category])
        rng.shuffle(items)
        for record in items[:take]:
            queries.append(
                EvalQuery(
                    doc_id=record.doc_id,
                    text=record.text,
                    category=record.category,
                    norm_text=record.norm_text,
                )
            )
            query_ids.add(record.doc_id)

    corpus_records = [r for r in records if r.doc_id not in query_ids]
    corpus = Corpus(
        doc_ids=[r.doc_id for r in corpus_records],
        texts=[r.text for r in corpus_records],
        categories=[r.category for r in corpus_records],
        norm_texts=[r.norm_text for r in corpus_records],
    )
    rng.shuffle(queries)
    return corpus, queries, allocation


def prepare(cfg: AppConfig, *, csv_path: Path | None = None, log=print) -> PreparedData:
    """Download (if needed), clean, deduplicate and split the dataset."""
    path = csv_path or cfg.paths.dataset_csv
    if not path.exists():
        download_dataset(path, url=cfg.data.dataset_url, log=log)
    records = load_records(path, cfg.data)
    stats = dict(getattr(load_records, "last_stats", {}))
    corpus, queries, allocation = split_heldout(
        records, n_queries=cfg.data.n_eval_queries, seed=cfg.data.seed
    )
    stats.update(
        {
            "corpus_size": len(corpus),
            "eval_queries": len(queries),
            "categories": len({r.category for r in records}),
            "categories_with_queries": sum(1 for v in allocation.values() if v > 0),
            "seed": cfg.data.seed,
            "deduplicate": cfg.data.deduplicate,
            "min_chars": cfg.data.min_chars,
        }
    )
    log(
        f"prepared corpus={stats['corpus_size']} eval_queries={stats['eval_queries']} "
        f"(rows_in_file={stats.get('rows_in_file')}, duplicates dropped={stats.get('dropped_duplicate')})"
    )
    return PreparedData(corpus=corpus, queries=queries, stats=stats)


def write_queries(queries: Sequence[EvalQuery], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for query in queries:
            fh.write(json.dumps(query.to_json(), ensure_ascii=False) + "\n")


def read_queries(path: Path) -> list[EvalQuery]:
    out: list[EvalQuery] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            out.append(EvalQuery(**row))
    return out


def iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)
