# Dataset schemas as found (inspected 2026-12-14)

The loaders in `finqa_eval/data.py` were written against the downloaded files, not the papers.

## FinQA `dataset/test.json` (github.com/czyssrs/FinQA)

A list of 1,147 examples. Top-level keys: `id`, `filename`, `pre_text` (list of sentences),
`post_text` (list of sentences), `table` (list of rows, row 0 is the header), `table_ori`, `qa`,
plus retriever outputs from the original paper (`table_retrieved`, `text_retrieved`, `*_all`), which we ignore.

`qa` keys: `question`, `answer` (string as written by the annotator, e.g. `"14%"`, sometimes empty),
`exe_ans`, `program`, `program_re`, `steps`, `gold_inds`, `ann_table_rows`, `ann_text_rows`,
`explanation`, `tfidftopn`, `model_input`.

Findings that shaped the loader:

- `exe_ans` is a float for 1,127 items and the string `"yes"`/`"no"` for 20. We keep the latter as
  `answer_type = "yes_no"`.
- Percentages are stored as decimal fractions (`answer: "14%"`, `exe_ans: 0.14464`). We flag an item
  as a percentage when `answer` contains `%` or the question contains "percent"; the matcher then
  also accepts the value times 100 for predictions written without a `%` sign.
- `gold_inds` keys are `table_<i>` (row index into `table`) and `text_<i>` (index into
  `pre_text + post_text`). Checked: all 585 `text_*` keys in the test set index the identical sentence.
  Every test item has at least one gold index.
- There is no scale field.

## TAT-QA `dataset_raw/tatqa_dataset_dev.json` (github.com/NExTplusplus/TAT-QA)

A list of 278 hybrid contexts; each has `table` (`{uid, table: list of rows}`), `paragraphs`
(`[{uid, order, text}]`, `order` is 1-based and contiguous) and `questions`.

Question keys: `uid`, `order`, `question`, `answer`, `derivation`, `answer_type`, `answer_from`,
`rel_paragraphs`, `req_comparison`, `scale`.

- 1,668 questions: arithmetic 718, span 701, multi-span 217, count 32. We keep arithmetic and span (1,419).
- `answer` is a number for arithmetic questions and a one-element list of strings for span questions.
- `scale` is one of `""`, `thousand`, `million`, `billion`, `percent`. The numeric answer is in table
  units (e.g. `1496.5` with `scale: million`).
- `answer_from` is `table`, `text` or `table-text`.
- Gold evidence: `rel_paragraphs` lists paragraph `order` values. There is **no** cell- or row-level
  table annotation in this file. We derive gold table rows heuristically: rows containing a number
  from `derivation` (arithmetic) or the answer string/number (span), for questions whose
  `answer_from` includes the table. This is noisier than FinQA's annotated evidence and is
  flagged in `meta.evidence_source`.
- Tables often have two header rows; `header_row_count` treats leading rows with an empty first
  cell as header continuation.

## Unified schema (`finqa_eval.data.Item`)

`id`, `dataset`, `question`, `table` (list of rows), `text_sentences` (FinQA sentences / TAT-QA
paragraphs), `gold_answer` (float or string), `answer_type` (`arithmetic`, `yes_no`, `span`),
`scale`, `gold_evidence` (`{"table_rows": [...], "sentences": [...]}`), and `meta` (program or
derivation, gold operands, percentage convention, evidence source).
