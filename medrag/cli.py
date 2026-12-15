"""Command line interface.

    python -m medrag all                 # download, build the index, run the eval
    python -m medrag download            # just fetch the dataset
    python -m medrag build               # build / resume the index
    python -m medrag eval                # run the eval and write results/eval_results.json
    python -m medrag calibrate           # re-derive the answerability thresholds
    python -m medrag ask "سؤالي"          # ask one question
    python -m medrag info                # show paths and index status
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Sequence

from .calibrate import calibrate
from .config import (
    AppConfig,
    DataConfig,
    EmbeddingConfig,
    GateConfig,
    GenerationConfig,
    Paths,
    RetrievalConfig,
    TextConfig,
)
from .data import prepare
from .evaluate import evaluate, format_table, save_results
from .generation import GenerationError, build_generator
from .index import (
    CORPUS_FILE,
    EMBEDDINGS_FILE,
    MANIFEST_FILE,
    PARTIAL_FILE,
    PARTIAL_STATE,
    QUERIES_FILE,
    build_index,
    index_is_complete,
    load_index,
)
from .pipeline import RAGPipeline


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--data-dir", type=Path, help="where questions.csv lives (default: ./data)")
    parser.add_argument("--cache-dir", type=Path, help="where the index is cached (default: ./.cache)")
    parser.add_argument("--results-dir", type=Path, help="where JSON results are written (default: ./results)")
    parser.add_argument("--n-queries", type=int, help="size of the held-out query set (default: 1000)")
    parser.add_argument("--seed", type=int, help="random seed for the held-out split")
    parser.add_argument(
        "--backend",
        choices=["sentence-transformers", "hashing"],
        help="embedding backend (default: sentence-transformers)",
    )
    parser.add_argument("--model", help="sentence-transformers model name")
    parser.add_argument("--device", help="torch device, e.g. cpu or cuda (default: cpu)")
    parser.add_argument("--batch-size", type=int, help="embedding batch size (default: 32)")
    parser.add_argument("--max-seq-length", type=int, help="encoder max tokens (default: 128)")
    parser.add_argument("--rrf-k", type=int, help="RRF constant (default: 60)")
    parser.add_argument("--depth", type=int, help="how many hits each retriever contributes (default: 100)")
    parser.add_argument("--no-normalize", action="store_true", help="disable Arabic letter normalisation")
    parser.add_argument("--no-stem", action="store_true", help="disable light stemming")
    parser.add_argument("--keep-stopwords", action="store_true", help="keep Arabic stopwords in BM25")
    parser.add_argument("--gate-dense", type=float, help="override the dense similarity threshold")
    parser.add_argument("--gate-lexical", type=float, help="override the lexical per-token threshold")
    parser.add_argument("--provider", choices=["none", "groq", "ollama"], help="answer generation provider")
    parser.add_argument("--groq-model", help="Groq model name")
    parser.add_argument("--ollama-model", help="Ollama model name")
    parser.add_argument("--ollama-host", help="Ollama base URL (default: http://localhost:11434)")
    parser.add_argument("--quiet", action="store_true", help="only print the final result")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m medrag",
        description="Hybrid Arabic medical retrieval with a deterministic answerability gate.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    for name, help_text in (
        ("download", "download the dataset CSV into the data directory"),
        ("build", "build (or resume) the BM25 and dense indexes"),
        ("eval", "run the evaluation harness and write results/eval_results.json"),
        ("calibrate", "re-derive the answerability gate thresholds"),
        ("all", "download, build and evaluate in one go"),
        ("info", "show resolved paths and index status"),
    ):
        command = sub.add_parser(name, help=help_text)
        _add_common(command)
        if name == "build":
            command.add_argument(
                "--max-seconds",
                type=float,
                default=None,
                help="stop the embedding build after N seconds; rerun to resume",
            )
            command.add_argument("--force", action="store_true", help="delete the cached index first")
        if name == "calibrate":
            command.add_argument(
                "--min-in-domain-rate",
                type=float,
                default=0.95,
                help="minimum share of in-domain questions that must stay answerable (default: 0.95)",
            )

    ask = sub.add_parser("ask", help="answer one question from the command line")
    _add_common(ask)
    ask.add_argument("query", nargs="+", help="the question text")
    ask.add_argument("--k", type=int, default=3, help="how many documents to return (default: 3)")
    ask.add_argument("--json", action="store_true", help="print machine-readable JSON")
    return parser


def config_from_args(args: argparse.Namespace) -> AppConfig:
    default_paths = Paths.default()
    paths = Paths(
        repo_root=default_paths.repo_root,
        data_dir=(args.data_dir.resolve() if args.data_dir else default_paths.data_dir),
        cache_dir=(args.cache_dir.resolve() if args.cache_dir else default_paths.cache_dir),
        results_dir=(args.results_dir.resolve() if args.results_dir else default_paths.results_dir),
        probes_path=default_paths.probes_path,
    )
    cfg = AppConfig(paths=paths)
    if args.n_queries is not None:
        cfg.data.n_eval_queries = args.n_queries
    if args.seed is not None:
        cfg.data.seed = args.seed
    if args.backend:
        cfg.embedding.backend = args.backend
    if args.model:
        cfg.embedding.model_name = args.model
    if args.device:
        cfg.embedding.device = args.device
    if args.batch_size:
        cfg.embedding.batch_size = args.batch_size
    if args.max_seq_length:
        cfg.embedding.max_seq_length = args.max_seq_length
    if args.rrf_k:
        cfg.retrieval.rrf_k = args.rrf_k
    if args.depth:
        cfg.retrieval.depth = args.depth
    if args.no_normalize:
        cfg.text.normalize = False
    if args.no_stem:
        cfg.text.light_stem = False
    if args.keep_stopwords:
        cfg.text.strip_stopwords = False
    if args.gate_dense is not None:
        cfg.gate.min_dense_similarity = args.gate_dense
    if args.gate_lexical is not None:
        cfg.gate.min_lexical_score_per_token = args.gate_lexical
    if args.provider:
        cfg.generation.provider = args.provider
    if args.groq_model:
        cfg.generation.groq_model = args.groq_model
    if args.ollama_model:
        cfg.generation.ollama_model = args.ollama_model
    if args.ollama_host:
        cfg.generation.ollama_host = args.ollama_host
    return cfg


def _log(args: argparse.Namespace):
    if getattr(args, "quiet", False):
        return lambda message: None
    return lambda message: print(message, flush=True)


def _reset_index(cfg: AppConfig, log=print) -> None:
    index_dir = cfg.paths.index_dir
    if index_dir.exists():
        shutil.rmtree(index_dir)
        log(f"removed {index_dir}")


def _build(cfg: AppConfig, args: argparse.Namespace, log=print) -> int:
    if getattr(args, "force", False):
        _reset_index(cfg, log=log)
    prepared = prepare(cfg, log=log)
    build_index(
        cfg,
        corpus=prepared.corpus,
        queries=prepared.queries,
        log=log,
        max_seconds=getattr(args, "max_seconds", None),
    )
    if not index_is_complete(cfg):
        log("index build is not finished yet; run the same command again to resume")
        return 2
    log(f"index ready in {cfg.paths.index_dir}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = config_from_args(args)
    log = _log(args)

    if args.command == "info":
        print(json.dumps(
            {
                "config": cfg.to_dict(),
                "index_complete": index_is_complete(cfg),
                "dataset_csv": str(cfg.paths.dataset_csv),
                "dataset_present": cfg.paths.dataset_csv.exists(),
                "index_dir": str(cfg.paths.index_dir),
                "results_json": str(cfg.paths.results_json),
                "probes": str(cfg.paths.probes_path),
            },
            indent=2,
            ensure_ascii=False,
        ))
        return 0

    if args.command == "download":
        prepared = prepare(cfg, log=log)
        print(json.dumps(prepared.stats, indent=2, ensure_ascii=False))
        return 0

    if args.command == "build":
        return _build(cfg, args, log=log)

    if args.command == "all":
        code = _build(cfg, args, log=log)
        if code != 0:
            return code
        results = evaluate(cfg, log=log)
        save_results(results, cfg.paths.results_json)
        print(format_table(results))
        print(f"\nwritten to {cfg.paths.results_json}")
        return 0

    if args.command == "eval":
        results = evaluate(cfg, log=log)
        save_results(results, cfg.paths.results_json)
        print(format_table(results))
        gate = results["gate"]
        print(
            f"\ngate: in-domain answer rate {gate['in_domain_answer_rate']:.3f}, "
            f"out-of-domain refusal rate {gate['out_of_domain_refusal_rate']} over "
            f"{gate['out_of_domain_probes']} probes"
        )
        print(f"written to {cfg.paths.results_json}")
        return 0

    if args.command == "calibrate":
        payload = calibrate(cfg, min_in_domain_answer_rate=args.min_in_domain_rate, log=log)
        print(json.dumps(payload["chosen"], indent=2))
        print(f"written to {cfg.paths.gate_json}")
        return 0

    if args.command == "ask":
        try:
            generator = build_generator(cfg.generation)
        except (GenerationError, ValueError) as exc:
            print(f"generation provider unavailable: {exc}", file=sys.stderr)
            return 1
        pipeline = RAGPipeline.from_config(cfg, generator=generator, log=log)
        answer = pipeline.ask(" ".join(args.query), k=args.k)
        if args.json:
            print(json.dumps(answer.to_dict(), indent=2, ensure_ascii=False))
        else:
            print(answer.format_text())
        return 0

    parser.error(f"unknown command {args.command!r}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
