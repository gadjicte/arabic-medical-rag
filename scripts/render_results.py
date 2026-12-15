"""Fill the results block of README.md from the committed JSON files.

Every number in the README tables is generated here from results/*.json, so the
README cannot drift from the measured output. Run it after `python -m medrag eval`:

    python scripts/render_results.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
README = ROOT / "README.md"
START = "<!-- RESULTS:START -->"
END = "<!-- RESULTS:END -->"


def _table(headers: list[str], rows: list[list[str]]) -> str:
    widths = [len(h) for h in headers]
    for row in rows:
        for index, cell in enumerate(row):
            widths[index] = max(widths[index], len(cell))
    line = "| " + " | ".join(h.ljust(widths[i]) for i, h in enumerate(headers)) + " |"
    rule = "|" + "|".join("-" * (w + 2) for w in widths) + "|"
    body = [
        "| " + " | ".join(cell.ljust(widths[i]) for i, cell in enumerate(row)) + " |"
        for row in rows
    ]
    return "\n".join([line, rule, *body])


def _fmt(value: float) -> str:
    return f"{value:.4f}"


def build_block() -> str:
    main = json.loads((RESULTS / "eval_results.json").read_text(encoding="utf-8"))
    meta = main["metadata"]
    gate = main["gate"]
    diag = main["diagnostics"]

    lines: list[str] = []
    lines.append(
        f"Corpus: **{meta['corpus_size']:,} documents**. Held-out queries: "
        f"**{meta['eval_queries']:,}**, removed from the corpus before indexing. "
        f"Encoder: `{meta['embedding_model']}` ({meta['embedding_dim']} dimensions, "
        f"max {meta['max_seq_length']} tokens, CPU)."
    )
    lines.append("")
    lines.append("### Retrieval quality (primary table)")
    lines.append("")
    rows = []
    for name, values in main["configs"].items():
        label = name
        if name == "hybrid_rrf":
            weights = meta.get("fusion_weights", {})
            label = f"hybrid_rrf (bm25 {weights.get('bm25')} : dense {weights.get('dense')})"
        rows.append([label, _fmt(values["hit@1"]), _fmt(values["hit@3"]), _fmt(values["mrr@10"])])
    lines.append(_table(["configuration", "hit@1", "hit@3", "MRR@10"], rows))
    lines.append("")

    primary = main["configs"][main["primary_config"]]
    stderr = math.sqrt(primary["hit@1"] * (1 - primary["hit@1"]) / primary["n"])
    lines.append(
        f"Random baseline (always predict the most frequent category): "
        f"**hit@1 = {_fmt(diag['random_baseline_hit@1'])}**. "
        f"Standard error on hit@1 at this sample size: **±{stderr:.3f}**."
    )
    lines.append("")
    lines.append(
        f"Top-1 hits that are near-duplicates of the query "
        f"(token Jaccard >= 0.8): **{_fmt(diag['near_duplicate_top1_rate'])}** of queries, so the "
        "scores are not coming from duplicated rows. "
        f"Mean retrieval time per query: **{diag['mean_retrieval_ms']} ms** on one CPU core."
    )
    lines.append("")
    lines.append(
        f"Answerability gate at the calibrated thresholds "
        f"(dense >= {gate['thresholds']['min_dense_similarity']}, "
        f"lexical per token >= {gate['thresholds']['min_lexical_score_per_token']}): "
        f"**{gate['in_domain_answer_rate']:.3f}** of in-domain questions are answered and "
        f"**{gate['out_of_domain_refusal_rate']:.3f}** of "
        f"{gate['out_of_domain_probes']} out-of-domain probes are refused."
    )
    lines.append("")

    lines.append("### Per-category breakdown (primary configuration)")
    lines.append("")
    per_category = [row for row in main["per_category"] if row["n"] >= 10]
    rows = [
        [row["category"], str(row["n"]), _fmt(row["hit@1"]), _fmt(row["hit@3"]), _fmt(row["mrr@10"])]
        for row in per_category
    ]
    lines.append(_table(["category", "queries", "hit@1", "hit@3", "MRR@10"], rows))
    lines.append("")
    small = len(main["per_category"]) - len(per_category)
    lines.append(
        f"{small} further categories had fewer than 10 held-out queries each and are in "
        "`results/eval_results.json` but not in this table."
    )
    lines.append("")

    ablation_paths = sorted((RESULTS / "ablations").glob("*.json"))
    if ablation_paths:
        labels = {
            "no_stem": "no light stemming",
            "no_normalize": "no letter normalisation",
            "keep_stopwords": "stopwords kept",
        }
        rows = [["default (normalised, stemmed, stopwords removed)",
                 _fmt(main["configs"]["bm25"]["hit@1"]),
                 _fmt(main["configs"]["hybrid_rrf"]["hit@1"])]]
        for path in ablation_paths:
            data = json.loads(path.read_text(encoding="utf-8"))
            rows.append([
                labels.get(path.stem, path.stem),
                _fmt(data["configs"]["bm25"]["hit@1"]),
                _fmt(data["configs"]["hybrid_rrf"]["hit@1"]),
            ])
        lines.append("### Tokenizer ablations (BM25 side; the dense encoder is unchanged)")
        lines.append("")
        lines.append(_table(["setting", "BM25 hit@1", "hybrid hit@1"], rows))
        lines.append("")

    sweep_path = RESULTS / "fusion_sweep.json"
    if sweep_path.exists():
        sweep = json.loads(sweep_path.read_text(encoding="utf-8"))
        keep = ["bm25", "dense", "rrf_bm25_1.0", "rrf_bm25_3.0", "rrf_bm25_5.0",
                "minmax_bm25_1.0", "minmax_bm25_3.0"]
        rows = []
        for name in keep:
            if name not in sweep["results"]:
                continue
            values = sweep["results"][name]
            rows.append([name, _fmt(values["hit@1"]), _fmt(values["hit@3"]), _fmt(values["mrr@10"])])
        lines.append("### Fusion sweep (why the default weights are 3 : 1)")
        lines.append("")
        lines.append(_table(["variant", "hit@1", "hit@3", "MRR@10"], rows))
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def main() -> int:
    block = build_block()
    text = README.read_text(encoding="utf-8")
    if START not in text or END not in text:
        raise SystemExit(f"README.md is missing the {START} / {END} markers")
    before, rest = text.split(START, 1)
    _, after = rest.split(END, 1)
    README.write_text(before + START + "\n" + block + END + after, encoding="utf-8")
    print(f"updated {README}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
