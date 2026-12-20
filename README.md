# fin-tableqa-eval

How well do open LLMs answer numerical questions over financial tables and text, how much of the
gap is retrieval and how much is reasoning, where exactly do they fail, and do they prefer an
answer position in multiple choice?

**Status: code complete, no model runs yet. Every result cell below is TBD until
`results/predictions/` contains real runs. Nothing in this repository is estimated.**

## Motivation

Financial QA is mostly numerical reasoning over semi-structured evidence: a table, a few
sentences around it, and a question whose answer is a difference, a ratio or a growth rate.
A single accuracy number hides why a system fails. A wrong answer may come from evidence that was
never retrieved, from picking the wrong cell, from arithmetic, from a sign or scale slip, or from
an answer the scorer could not parse. These call for different fixes, so the evaluation has to
attribute failures, not only count them.

This project runs two experiments on FinQA and TAT-QA:

1. **Context conditions.** Each question is asked closed-book, with the full table and text, with
   BM25-retrieved evidence (top 3 rows + top 3 sentences), and with gold evidence only (oracle).
   Retrieval recall against gold evidence is logged, so a failure in the retrieved condition can be
   attributed to retrieval or to reasoning. An ablation compares markdown with row-wise table
   serialisation.
2. **Positional bias.** FinQA questions are turned into 4-option multiple choice with rule-based
   distractors and asked in all 4 cyclic rotations, so the gold answer sits at A, B, C and D once each.

The second experiment is inspired by Domyn's paper *Tracing Positional Bias in Financial
Decision-Making: Mechanistic Insights from Qwen2.5*. **Ours is a behavioural study, not a
mechanistic one.** We measure only input-output behaviour (which letter is chosen as the option
order changes). We do not inspect attention heads, activations or circuits, and nothing here
confirms or refutes the paper's mechanistic claims.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_data.py        # FinQA test + TAT-QA dev into data/raw/ (gitignored)
python -m pytest -q                    # no model calls, no network
```

Models are listed in `configs/models.yaml`. The default assumes Ollama on
`http://localhost:11434/v1`; any OpenAI-compatible endpoint works (vLLM, Groq, llama.cpp), and
`backend: hf` runs a Hugging Face model locally (`pip install -r requirements-optional.txt`).
API keys are read from the environment variable named in `api_key_env` and are never written to disk.

With Ollama, pull the models you want and raise the context window, since a full FinQA page can
exceed the default and would be truncated silently:

```bash
OLLAMA_CONTEXT_LENGTH=8192 ollama serve
```

## Reproducing every number

```bash
make all
```

This runs `download_data.py`, `run_eval.py`, `run_mcq.py` and `make_report.py` with
`configs/main.yaml`. Individual steps:

```bash
python scripts/run_eval.py --config configs/main.yaml [--limit N] [--models ...] [--conditions ...]
python scripts/run_mcq.py  --config configs/main.yaml [--limit N] [--models ...]
python scripts/make_report.py --config configs/main.yaml
```

- The item subsets are fixed: `data/splits/*.json` holds the sampled ids (seed 13; 300 FinQA test,
  300 TAT-QA dev, 200 FinQA items for multiple choice) and is committed.
- Generation uses temperature 0, `max_tokens` 512 and seed 0; all three are stored with every prediction.
- Every raw response is cached in `results/raw/<run>/<model>/<condition>/<id>.json`, keyed on a hash
  of the full prompt and the generation settings. Interrupted runs resume, and nothing is queried twice.
  The raw cache is gitignored; the scored per-item rows in `results/predictions/<run>/*.jsonl`
  (including the full response text, latency and token counts) are committed.
- `make_report.py` reads only `results/predictions/` and writes `results/summary.csv`,
  `results/tables/*.md`, `results/REPORT.md`, `plots/*.png`, `results/error_review.csv` and the
  results section of this README.
- `make smoke` runs 20 items per dataset and 20 multiple-choice items on the small model under a
  separate run name.

## Method details

**Data.** FinQA `test.json` and TAT-QA `tatqa_dataset_dev.json` from the official repositories. The
schemas as actually found are documented in [docs/SCHEMA.md](docs/SCHEMA.md). TAT-QA is restricted
to arithmetic and span questions. Both are normalised to one schema (`finqa_eval/data.py`).

**Conditions.** `closed_book`, `full_context`, `retrieved`, `oracle`, and the ablation
`full_context_rowwise`. Header rows are always shown with retrieved or oracle rows. FinQA oracle
evidence is the annotated `gold_inds`. TAT-QA annotates relevant paragraphs but not table cells, so
its gold table rows are derived heuristically from the derivation or answer string.

**Prompts.** `prompts/*_v1.txt`: a short instruction, the context, the question, step-by-step
reasoning, then a final line `Answer: <value>`.

**Scoring** (`finqa_eval/scoring.py`).

- The answer is taken from the last `Answer:` line. Commas, currency signs, `%`, parentheses for
  negatives and scale words (thousand, million, billion, attached k/m/bn) are parsed.
- An extraction failure (no `Answer:` line, or no number for a numeric question) is reported as its
  own rate. The headline accuracy counts it as not correct, and accuracy given a parsed answer is
  reported next to it.
- Numeric match: relative error at most 1e-2, or the gold value rounds to the prediction at the
  prediction's precision (so `14%` matches 14.464%; needs at least 2 significant digits).
- Percent rule: a prediction with `%` may match gold as written or divided by 100. Without `%` it
  must match gold as written, except that for percentage questions the other convention is also
  accepted (FinQA stores 14.46% as 0.1446; TAT-QA stores it as 14.46 with scale `percent`).
- Scale rule (TAT-QA): a prediction that states a scale word must agree with gold after scaling.
  A prediction without a scale word may match the table-unit value or the fully expanded value.
  This is more lenient than the official TAT-QA metric, which also requires the scale to be predicted.
- Span answers: exact match after normalisation (lowercase, punctuation and articles removed).
  Numeric spans are compared numerically.

**Statistics.** 95% percentile-bootstrap CIs (2,000 resamples) for every accuracy; exact McNemar
tests for paired conditions; chi-square against uniform for letter choices. P-values are not
corrected for multiple comparisons.

**Error taxonomy** (`finqa_eval/taxonomy.py`). Each wrong answer gets the first matching label:
`extraction_failure`, `sign_error`, `scale_error` (off by x100, x1000 or x1e6), `rounding_near_miss`
(within 5%), `retrieval_miss` (retrieved condition, gold evidence not fully retrieved),
`arithmetic_error` (all gold operands appear in the reasoning) or `wrong_operand` (they do not),
`span_mismatch`, `other`. `results/error_review.csv` samples 50 errors per model with an empty
`manual_label` column for hand review; the report never overwrites that file once it exists.

**Positional bias** (`finqa_eval/mcq.py`). Distractors: a scale error (x100 or /100), a sign flip,
and either the result of a different operation on the same operands (single-step programs) or a
perturbation of 10 to 30%. Options are pairwise distinct beyond the matching tolerance. Because
every option occupies every position exactly once across the 4 rotations, a position-independent
chooser picks each letter equally often regardless of its accuracy, which is what the chi-square
test checks. Reported: accuracy by gold position, consistency (same underlying option in all 4
rotations), letter distribution overall and when wrong, and permutation-averaged accuracy.

## Data validation (no model needed)

Before any model is called, `make validate` (or `python scripts/validate_data.py`) checks the data
pipeline and writes [`results/data_validation.json`](results/data_validation.json). These numbers
come from that file.

**Normalisation.** 1,147 FinQA test questions and 1,419 TAT-QA dev questions (2,566 total) load into
the unified schema. The fixed subsets: FinQA 300 items (294 arithmetic, 6 yes/no; on average 5.6
table body rows and 23.8 text sentences), TAT-QA 300 items (161 arithmetic, 139 span; 8.0 rows and
5.1 sentences).

**BM25 retrieval recall against gold evidence** (k rows + k sentences per question). "All gold
retrieved" is the share of questions whose gold evidence is retrieved completely, which caps what
the `retrieved` condition can achieve:

| Dataset | k | Row recall | Sentence recall | All gold retrieved |
|---|---|---|---|---|
| FinQA (299 items with gold evidence) | 1 | 59.4% | 59.6% | 40.5% |
| | 3 | 89.8% | 76.7% | 76.6% |
| | 5 | 96.3% | 83.7% | 87.0% |
| TAT-QA (289 items with gold evidence) | 1 | 59.5% | 64.4% | 52.6% |
| | 3 | 90.7% | 90.4% | 84.8% |
| | 5 | 97.3% | 97.1% | 95.5% |

With the default k = 3, roughly 1 in 4 FinQA questions and 1 in 7 TAT-QA questions lose part of
their evidence at retrieval. Errors on those items are tagged `retrieval_miss` rather than counted
as reasoning failures. FinQA's lower sentence recall reflects its longer text (about 24 sentences
per page).

**Multiple choice.** All 200 positional-bias items build with three distinct distractors (0 failures).

## Results

<!-- RESULTS:START (generated by scripts/make_report.py; do not edit) -->

TBD: no runs have been completed yet, so there are no results to report.

<!-- RESULTS:END -->

A findings note will be written in [WRITEUP.md](WRITEUP.md) after the full runs.

## Limitations

- **Subset size.** 300 items per dataset and 200 multiple-choice items. Confidence intervals are
  wide, and small differences between models or conditions will not be resolvable.
- **Quantised local models.** The default Ollama tags are 4-bit quantised builds. Results describe
  those builds, not the full-precision checkpoints, and temperature 0 does not guarantee bitwise
  determinism across hardware or runtime versions.
- **Rule-based taxonomy.** Labels come from the final number and string matching on the reasoning.
  `wrong_operand` vs. `arithmetic_error` only checks whether gold operand values appear in the
  text. The labels need the manual review pass before they are trusted.
- **Behavioural, not mechanistic.** The positional-bias experiment observes choices only.
- **Rule-based distractors.** Some are implausible in context (for example a negative share), which
  makes the multiple-choice task easier than the open-ended one. Position effects are still
  measurable, but absolute multiple-choice accuracy should not be compared with Experiment 1.
- **Letter-choice tests.** The 4 rotations of an item are not independent draws, so the chi-square
  p-values are approximate.
- **TAT-QA evidence and scale.** Gold table rows are heuristic, so TAT-QA oracle and recall numbers
  are less reliable than FinQA's. Our scale handling is more lenient than the official metric, and
  multi-span and count questions are excluded, so numbers are not comparable to the leaderboard.
- **Closed-book is not a clean memorisation test.** Many questions are unanswerable without the
  document, so low closed-book accuracy is expected; a correct closed-book answer suggests either
  memorisation or a question that leaks its answer.
- **Retrieval.** BM25 over rows and sentences within one document; this is evidence selection on a
  page, not corpus-level retrieval.
- **Prompt sensitivity.** One prompt per condition, no prompt search.

## Citations

- Chen et al., *FinQA: A Dataset of Numerical Reasoning over Financial Data*, EMNLP 2021.
  https://github.com/czyssrs/FinQA
- Zhu et al., *TAT-QA: A Question Answering Benchmark on a Hybrid of Tabular and Textual Content in
  Finance*, ACL 2021. https://github.com/NExTplusplus/TAT-QA
- Dimino et al. (Domyn), *Tracing Positional Bias in Financial Decision-Making: Mechanistic Insights
  from Qwen2.5*, 2025.

The datasets are downloaded from their official repositories and are not redistributed here; they
keep their own licenses. The code is MIT licensed, Copyright (c) 2026 Prakhar Raj Singhal.
