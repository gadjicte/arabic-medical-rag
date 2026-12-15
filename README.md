<<<<<<< HEAD
# Arabic Medical Retrieval-Augmented QA

A retrieval-augmented system over 47,705 Arabic medical consultation questions:
hybrid BM25 + dense retrieval merged with reciprocal rank fusion, cited answers,
a deterministic answerability gate that refuses instead of guessing, and an
evaluation harness that reports hit@1, hit@3 and MRR with a per-category
breakdown.

Everything runs locally on CPU. No GPU, no paid API key, no service account.

## What this repository does, and what it does not

The dataset ([`Youssefx64/Medical-Consultation-Questions-in-Arabic`](https://huggingface.co/datasets/Youssefx64/Medical-Consultation-Questions-in-Arabic))
ships exactly two columns: `Question` and `Category`. There is **no answer
column**. That single fact decides the design of this project, so it is stated
here before any number:

| piece | what it is |
| --- | --- |
| document | the consultation text itself (the patient's own description) |
| query | a held-out consultation that was removed from the corpus |
| citation | the source record id plus its medical category |
| relevance label | the query's category: a retrieved document is "relevant" when its category matches |

Of the 47,705 rows, 4 are dropped as too short and 101 as exact duplicates
after normalisation, leaving 47,600 records: 1,000 become the held-out query set
and 46,600 stay in the corpus that is indexed.

So this is a **similar-case retrieval** system: given a new question, return the
closest previously asked consultations and cite them. It is not an answer
generator and the headline metric is **category agreement, not answer
accuracy**. Every number below is measured by `python -m medrag eval` on the
held-out split; none of them is an estimate.

## Quick start

```bash
git clone <your-fork-url> arabic-medical-rag
cd arabic-medical-rag
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m medrag all
```

`python -m medrag all` is the one command: it downloads the dataset (12.6 MB),
cleans and splits it, builds the BM25 and dense indexes, runs the evaluation and
writes `results/eval_results.json`. The first run also downloads the embedding
model (about 470 MB) from Hugging Face.

On a CPU-only Linux machine the default `torch` wheel drags in CUDA. To keep the
install small:

```bash
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

Then ask a question:

```bash
python -m medrag ask "أعاني من ألم في المعدة بعد الأكل وأشعر بحرقة"
```

## Results

<!-- RESULTS:START -->
Corpus: **46,600 documents**. Held-out queries: **1,000**, removed from the corpus before indexing. Encoder: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (384 dimensions, max 128 tokens, CPU).

### Retrieval quality (primary table)

| configuration                     | hit@1  | hit@3  | MRR@10 |
|-----------------------------------|--------|--------|--------|
| bm25                              | 0.6270 | 0.8120 | 0.7280 |
| dense                             | 0.5550 | 0.7130 | 0.6516 |
| hybrid_rrf (bm25 3.0 : dense 1.0) | 0.6380 | 0.8200 | 0.7365 |
| hybrid_minmax                     | 0.6420 | 0.8160 | 0.7384 |

Random baseline (chance agreement: the probability that two independent draws from the corpus share a category, computed as the sum of squared category proportions): **hit@1 = 0.1511**. Standard error on hit@1 at this sample size: **±0.015**.

Top-1 hits that are near-duplicates of the query (token Jaccard >= 0.8): **0.0030** of queries, so the scores are not coming from duplicated rows. Mean retrieval time per query: **2.91 ms** on one CPU core.

Answerability gate at the calibrated thresholds (dense >= 0.68, lexical per token >= 0.0): **0.967** of in-domain questions are answered and **0.917** of 24 out-of-domain probes are refused.

### Per-category breakdown (primary configuration)

| category                         | queries | hit@1  | hit@3  | MRR@10 |
|----------------------------------|---------|--------|--------|--------|
| أمراض نسائية                     | 303     | 0.8086 | 0.9439 | 0.8785 |
| الصحة الجنسية                    | 156     | 0.8590 | 0.9679 | 0.9087 |
| أمراض العضلات والعظام و المفاصل  | 77      | 0.6494 | 0.8701 | 0.7723 |
| الطب العام                       | 74      | 0.3378 | 0.5946 | 0.5080 |
| أمراض نفسية                      | 52      | 0.6731 | 0.8846 | 0.7800 |
| الأمراض الجلدية                  | 35      | 0.6000 | 0.7714 | 0.7000 |
| أمراض الجهاز الهضمي              | 32      | 0.5312 | 0.7812 | 0.6698 |
| جراحة عامة                       | 30      | 0.4000 | 0.8667 | 0.6084 |
| أمراض الأطفال                    | 25      | 0.5200 | 0.8800 | 0.6720 |
| تغذية                            | 23      | 0.5217 | 0.7391 | 0.6580 |
| علم الصيدلة                      | 23      | 0.2609 | 0.7391 | 0.5205 |
| امراض العيون                     | 22      | 0.8182 | 0.9545 | 0.8977 |
| أمراض المسالك البولية والتناسلية | 20      | 0.4000 | 0.7000 | 0.5458 |
| أمراض الأسنان                    | 20      | 0.6500 | 0.7500 | 0.7246 |
| ارتفاع ضغط الدم                  | 11      | 0.7273 | 0.9091 | 0.8182 |

41 further categories had fewer than 10 held-out queries each and are in `results/eval_results.json` but not in this table.

### Tokenizer ablations (BM25 side; the dense encoder is unchanged)

| setting                                          | BM25 hit@1 | hybrid hit@1 |
|--------------------------------------------------|------------|--------------|
| default (normalised, stemmed, stopwords removed) | 0.6270     | 0.6380       |
| stopwords kept                                   | 0.6210     | 0.6250       |
| no letter normalisation                          | 0.5980     | 0.6140       |
| no light stemming                                | 0.5960     | 0.6140       |

### Fusion sweep (why the default weights are 3 : 1)

| variant         | hit@1  | hit@3  | MRR@10 |
|-----------------|--------|--------|--------|
| bm25            | 0.6270 | 0.8120 | 0.7280 |
| dense           | 0.5550 | 0.7130 | 0.6516 |
| rrf_bm25_1.0    | 0.6230 | 0.7960 | 0.7209 |
| rrf_bm25_3.0    | 0.6380 | 0.8200 | 0.7365 |
| rrf_bm25_5.0    | 0.6280 | 0.8240 | 0.7323 |
| minmax_bm25_1.0 | 0.6310 | 0.8080 | 0.7289 |
| minmax_bm25_3.0 | 0.6420 | 0.8160 | 0.7384 |
<!-- RESULTS:END -->

## What the evaluation measures

* **hit@1** - the top-1 retrieved document carries the same category as the
  held-out query.
* **hit@3** - at least one of the top 3 retrieved documents does.
* **MRR@10** - mean of `1 / rank` of the first same-category document within the
  top 10, 0 if none.
* **per-category breakdown** - the same three numbers split by the query's
  category, so a reader can see where the system fails instead of trusting one
  aggregate.
* **gate metrics** - how often the answerability gate answers an in-domain
  question, and how often it refuses a hand-written out-of-domain probe.
* **diagnostics** - the random baseline for the same label, the near-duplicate
  rate of top-1 hits, and the mean retrieval latency.

The split is deterministic (`seed = 13`): stratified by category, proportional to
category size with at least one query per category that has two or more records,
and every query is removed from the corpus before indexing, so nothing can
retrieve itself.

## Architecture

```
question
   |
   +--> Arabic normalisation + light stemming (shared by both retrievers)
   |
   +--> BM25 (rank_bm25)  ---- top 100 ----+
   |                                       +--> reciprocal rank fusion --> gate --> cited answer
   +--> dense encoder  ---- top 100 ----+        (bm25 weight 3 : dense weight 1)
        (paraphrase-multilingual-MiniLM-L12-v2, 384-d, CPU)
```

Reciprocal rank fusion (Cormack et al., 2009) sums `weight / (k + rank)` over the
lists each retriever contributes, with `k = 60`. It only uses ranks, so BM25
scores and cosine similarities never need a common scale.

The **answerability gate** is two absolute thresholds on signals that are
comparable across queries: the cosine similarity of the best dense hit, and the
best BM25 score divided by the number of query tokens. If either is below its
threshold the system refuses and says why. There is no randomness in it. The
thresholds are not hand-picked: `python -m medrag calibrate` sweeps them against
the held-out questions (positives) and a set of hand-written out-of-domain probes
(negatives) and keeps the point that rejects the most out-of-domain questions
while answering at least 95% of the in-domain ones.

| module | responsibility |
| --- | --- |
| `medrag/config.py` | dataclass config, path resolution, environment overrides |
| `medrag/arabic.py` | normalisation (diacritics, alef/yaa/taa-marbuta), light stemming, stopwords |
| `medrag/data.py` | download, cleaning, deduplication, stratified held-out split |
| `medrag/embeddings.py` | embedding backends: `sentence-transformers` and a numpy `hashing` fallback |
| `medrag/index.py` | BM25 index, dense index, resumable encoding, cache manifest |
| `medrag/retrieval.py` | top-k, RRF, min-max fusion, the three retrievers |
| `medrag/gate.py` | deterministic answerability gate |
| `medrag/generation.py` | optional answer providers: none / Groq / Ollama |
| `medrag/pipeline.py` | question to cited answer, end to end |
| `medrag/evaluate.py` | metrics, per-category breakdown, diagnostics |
| `medrag/calibrate.py` | gate threshold sweep |
| `medrag/cli.py` | the command line |

Two implementation notes that matter on a laptop:

* **Resumable embedding build.** Encoding 46,600 texts on one CPU core takes
  about 23 minutes. The build checkpoints a memory-mapped `.npy` every ten
  batches, so an interrupted run continues where it stopped instead of starting
  over (`--max-seconds` stops it deliberately).
* **Sparse BM25 scoring.** `rank_bm25`'s `get_scores` rebuilds a corpus-length
  array for every query token (about 0.2 s per query at 46k documents). The
  index keeps a postings list instead and applies the same formula to only the
  documents that contain the token: identical scores, 0.2 ms per query. A unit
  test checks the two agree.

## Command reference

| command | what it does |
| --- | --- |
| `python -m medrag all` | download, build, evaluate |
| `python -m medrag download` | download and print dataset statistics |
| `python -m medrag build` | build or resume the index (`--max-seconds`, `--force`) |
| `python -m medrag eval` | evaluate and write `results/eval_results.json` |
| `python -m medrag calibrate` | re-derive the gate thresholds, write `results/gate_calibration.json` |
| `python -m medrag ask "..."` | one question, with citations (`--json` for machine output) |
| `python -m medrag info` | resolved paths and index status |
| `python scripts/sweep_fusion.py` | fusion weight sweep, write `results/fusion_sweep.json` |
| `python scripts/render_results.py` | regenerate the results block of this README from the JSON |
| `python -m unittest discover -s tests -t .` | unit tests, no model download needed |

Every command accepts `--backend hashing` (a numpy character n-gram encoder, no
torch) and `--data-dir`, `--cache-dir`, `--results-dir`. Nothing in the code
hardcodes an absolute path; the repository root is derived from the package
location and the three directories can be moved with environment variables
(`MEDRAG_DATA_DIR`, `MEDRAG_CACHE_DIR`, `MEDRAG_RESULTS_DIR`).

## Optional answer generation

Retrieval and evaluation never call a model. Generation is a separate, optional
last layer with a provider switch:

```bash
# default: retrieval only, returns the retrieved consultations with citations
python -m medrag ask "عندي حبوب في الوجه"

# free Groq key: https://console.groq.com
export GROQ_API_KEY=...
python -m medrag ask "عندي حبوب في الوجه" --provider groq

# local model through Ollama
ollama pull qwen2.5:1.5b-instruct
python -m medrag ask "عندي حبوب في الوجه" --provider ollama
```

Both providers get the top 3 retrieved passages and are instructed to answer only
from them, cite them as `[1] [2] [3]`, and say when the passages do not cover the
question. A provider error never invents an answer: the pipeline falls back to
retrieval-only output and says so.

## What was tried and what did not work

All numbers below are from the same held-out split (1,000 queries, 46,600
documents) and the same encoder.

* **Equal-weight RRF was worse than BM25 alone.** With weights 1:1, RRF scored
  0.6230 hit@1 against BM25's 0.6270: the weaker dense list was pulling good
  lexical hits down. Weighting BM25 3:1 fixed the direction (0.6380). The honest
  reading is that the two are within one standard error (±0.015) of each other:
  the hybrid matches BM25 here, it does not clearly beat it. Patient questions
  are lexically repetitive, which is exactly the regime where BM25 is hard to
  beat.
* **Min-max fusion instead of RRF.** At 3:1 it scored 0.6420 hit@1, a tie within
  noise. It is not the default because it normalises each query's scores against
  the whole corpus, so its behaviour depends on the score spread of the query
  rather than on ranks alone.
* **The lexical gate signal did not discriminate.** Out-of-domain probes had a
  *higher* median BM25 score per token (2.19) than in-domain questions (1.56),
  because a short off-topic question that shares one common word with a
  consultation scores high. The calibration sweep therefore set that threshold
  to 0.0 and the gate rests on dense similarity alone. Keeping the term is still
  worth it: raising it re-enables the lexical test if a corpus needs it.
* **Tokenizer ablations all went the wrong way.** Removing light stemming
  dropped BM25 hit@1 to 0.5960; disabling letter normalisation gave 0.5980;
  keeping stopwords gave 0.6210, against 0.6270 for the default pipeline.
* **A torch-free hashing encoder is not a substitute.** The character n-gram
  fallback scored 0.117 hit@1 on a 60-query smoke run against 0.267 for BM25. It
  ships only so the tests and CI can run without downloading a model.
* **Longer sequences bought nothing.** The tokenised questions have a median of
  49 tokens and a 90th percentile of 58, so the 128-token limit is not the
  bottleneck; raising it only costs time.

## Limitations

1. **Category agreement is not answer accuracy.** The dataset has no answers and
   no relevance judgements, so the metric is a proxy. Adjacent categories overlap
   heavily (sexual health and gynecology alone are about half the corpus), so some
   "misses" are clinically reasonable neighbours, and the ceiling for this metric
   is unknown. Do not quote these numbers as "accuracy".
2. **The fusion weights and gate thresholds were chosen on the same held-out
   queries that are reported.** There is no separate development split, which
   makes the headline number slightly optimistic. With n = 1,000 the standard
   error on hit@1 is about ±0.015, so differences smaller than that are noise.
3. **The gate's out-of-domain measurement rests on 24 hand-written probes**, not
   a real out-of-distribution benchmark, and the lexical half of the gate is
   disabled by calibration. A confidently-worded off-topic question can still get
   through.
4. **No generation quality is measured.** The default path returns retrieved
   documents; the Groq and Ollama providers were written but not exercised
   against a live endpoint in this environment (no key, no local Ollama), so their
   answer quality is unmeasured and their only tested behaviour is the failure
   path.
5. **One small encoder, no reranking, no query expansion.** A cross-encoder
   reranker over the top 50 is the obvious next step and would probably help more
   than any tuning above. It was left out to keep the project CPU-only and
   dependency-light.

This is a retrieval demo on public consultation text. It is not medical advice
and it does not diagnose.

## Project layout

```
arabic-medical-rag/
  medrag/               package (see the module table above)
  scripts/              sweep_fusion.py, render_results.py
  tests/                unit tests (Arabic text, fusion, gate, pipeline)
  probes/               hand-written out-of-domain questions for gate calibration
  results/              eval_results.json, gate_calibration.json, fusion_sweep.json, ablations/
  data/                 dataset CSV (gitignored, re-downloaded on demand)
  .cache/               built index and model cache (gitignored)
  requirements.txt
```

`results/eval_results.json` is committed on purpose: it carries the corpus size,
the query count, the seed, the model name, library versions, the platform and the
corpus fingerprint next to the metrics, so the table above can be traced back to
one run.

## Data and license

The dataset is published under Apache-2.0 by its uploader, and the dataset card
describes it as Arabic medical questions collected from the Altibbi health
platform. This repository does not redistribute the data: `python -m medrag
download` fetches it from Hugging Face. The code is MIT licensed.

The dataset is real patient questions, including sensitive topics. Use it for
research and portfolio work, not for clinical decisions.
