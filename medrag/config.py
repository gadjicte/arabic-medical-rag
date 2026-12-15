"""Configuration objects and path resolution.

Nothing in this package hardcodes an absolute path. The repository root is
derived from the location of this file, and every directory can be overridden
with an environment variable (useful for CI or for keeping large caches off a
small disk).
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parent

DEFAULT_DATASET_REPO = "Youssefx64/Medical-Consultation-Questions-in-Arabic"
DEFAULT_DATASET_FILE = "questions.csv"
DEFAULT_DATASET_URL = (
    f"https://huggingface.co/datasets/{DEFAULT_DATASET_REPO}/resolve/main/{DEFAULT_DATASET_FILE}"
)
DEFAULT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def _env_path(name: str, default: Path) -> Path:
    raw = os.environ.get(name)
    if raw:
        return Path(raw).expanduser().resolve()
    return default


@dataclass(frozen=True)
class Paths:
    """Filesystem layout used by every command."""

    repo_root: Path
    data_dir: Path
    cache_dir: Path
    results_dir: Path
    probes_path: Path

    @classmethod
    def default(cls) -> "Paths":
        repo_root = REPO_ROOT
        return cls(
            repo_root=repo_root,
            data_dir=_env_path("MEDRAG_DATA_DIR", repo_root / "data"),
            cache_dir=_env_path("MEDRAG_CACHE_DIR", repo_root / ".cache"),
            results_dir=_env_path("MEDRAG_RESULTS_DIR", repo_root / "results"),
            probes_path=repo_root / "probes" / "out_of_domain.jsonl",
        )

    @property
    def dataset_csv(self) -> Path:
        return self.data_dir / DEFAULT_DATASET_FILE

    @property
    def index_dir(self) -> Path:
        return self.cache_dir / "index"

    @property
    def results_json(self) -> Path:
        return self.results_dir / "eval_results.json"

    @property
    def gate_json(self) -> Path:
        return self.results_dir / "gate_calibration.json"


@dataclass
class DataConfig:
    dataset_url: str = DEFAULT_DATASET_URL
    n_eval_queries: int = 1000
    seed: int = 13
    min_chars: int = 15
    deduplicate: bool = True


@dataclass
class TextConfig:
    """Arabic normalisation settings, shared by BM25 and the dense encoder."""

    normalize: bool = True
    light_stem: bool = True
    strip_stopwords: bool = True
    min_token_chars: int = 2


@dataclass
class EmbeddingConfig:
    backend: str = "sentence-transformers"  # "sentence-transformers" | "hashing"
    model_name: str = DEFAULT_MODEL
    device: str = "cpu"
    batch_size: int = 32
    max_seq_length: int = 128
    hashing_dim: int = 512


@dataclass
class RetrievalConfig:
    depth: int = 100
    rrf_k: int = 60
    bm25_k1: float = 1.5
    bm25_b: float = 0.75
    # Fusion weights, chosen with scripts/sweep_fusion.py; see
    # results/fusion_sweep.json and the README.
    bm25_weight: float = 3.0
    dense_weight: float = 1.0


@dataclass
class GateConfig:
    """Thresholds for the deterministic answerability gate.

    The defaults below are the values produced by `python -m medrag calibrate`
    on the held-out split shipped with this repository; see
    results/gate_calibration.json for the sweep that produced them.
    """

    min_dense_similarity: float = 0.68
    # Calibration set this term to 0.0: the lexical signal did not separate
    # in-domain from out-of-domain questions (see results/gate_calibration.json
    # and the "what did not work" section of the README), so the gate rests on
    # the dense similarity. Raising it re-enables the lexical test.
    min_lexical_score_per_token: float = 0.0


@dataclass
class GenerationConfig:
    """Optional answer-generation layer. Off by default: retrieval only."""

    provider: str = "none"  # "none" | "groq" | "ollama"
    groq_model: str = "llama-3.1-8b-instant"
    ollama_model: str = "qwen2.5:1.5b-instruct"
    ollama_host: str = "http://localhost:11434"
    timeout_seconds: int = 60
    max_context_docs: int = 3


@dataclass
class AppConfig:
    paths: Paths = field(default_factory=Paths.default)
    data: DataConfig = field(default_factory=DataConfig)
    text: TextConfig = field(default_factory=TextConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    gate: GateConfig = field(default_factory=GateConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["paths"] = {k: str(v) for k, v in payload["paths"].items()}
        return payload

    def save(self, path: Path | None = None) -> Path:
        target = path or (self.paths.cache_dir / "config.json")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: Path) -> "AppConfig":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        paths = Paths(**{k: Path(v) for k, v in payload["paths"].items()})
        return cls(
            paths=paths,
            data=DataConfig(**payload["data"]),
            text=TextConfig(**payload["text"]),
            embedding=EmbeddingConfig(**payload["embedding"]),
            retrieval=RetrievalConfig(**payload["retrieval"]),
            gate=GateConfig(**payload["gate"]),
            generation=GenerationConfig(**payload["generation"]),
        )
