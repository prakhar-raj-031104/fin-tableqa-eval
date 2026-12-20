"""Check the data pipeline before spending any model time. No model or GPU needed.

Reports:
  * how many questions each dataset yields after normalisation into the unified schema
  * the answer-type mix and table/text size of the fixed evaluation subsets
  * BM25 retrieval recall against gold evidence at k = 1, 3, 5
    (row recall, sentence recall, and the share of questions whose gold evidence is
    retrieved completely, which bounds what the `retrieved` condition can achieve)
  * whether every multiple-choice item can be built

Writes results/data_validation.json and prints it.

Example:
    python scripts/download_data.py
    python scripts/validate_data.py
"""

from __future__ import annotations

import json
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from finqa_eval.data import header_row_count, load_dataset, load_subset  # noqa: E402
from finqa_eval.mcq import make_mcq  # noqa: E402
from finqa_eval.retrieval import BM25Retriever, recall_at_k  # noqa: E402

SPLITS = {
    "finqa": "data/splits/finqa_test_300_seed13.json",
    "tatqa": "data/splits/tatqa_dev_300_seed13.json",
}
MCQ_SPLIT = "data/splits/finqa_mcq_200_seed13.json"
MCQ_SEED = 13


def _mean(xs: list[float]) -> float | None:
    return round(st.mean(xs), 3) if xs else None


def retrieval_recall(items, retriever, k: int) -> dict:
    rows, sents, complete, with_gold = [], [], 0, 0
    for item in items:
        rc = recall_at_k(item, retriever.retrieve(item, k, k))
        if rc["row_recall"] is not None:
            rows.append(rc["row_recall"])
        if rc["sent_recall"] is not None:
            sents.append(rc["sent_recall"])
        if rc["row_recall"] is not None or rc["sent_recall"] is not None:
            with_gold += 1
            complete += rc["row_recall"] in (None, 1.0) and rc["sent_recall"] in (None, 1.0)
    return {
        "row_recall": _mean(rows),
        "items_with_gold_rows": len(rows),
        "sentence_recall": _mean(sents),
        "items_with_gold_sentences": len(sents),
        "all_gold_evidence_retrieved": round(complete / with_gold, 3) if with_gold else None,
        "items_with_any_gold": with_gold,
    }


def main() -> None:
    import os

    os.chdir(ROOT)
    report: dict = {"normalised_questions": {}, "subsets": {}, "bm25_recall": {}}
    for name in SPLITS:
        report["normalised_questions"][name] = len(load_dataset(name))

    retriever = BM25Retriever()
    for name, split in SPLITS.items():
        items = load_subset(name, split)
        types: dict[str, int] = {}
        for item in items:
            types[item.answer_type] = types.get(item.answer_type, 0) + 1
        report["subsets"][name] = {
            "items": len(items),
            "answer_types": types,
            "mean_table_body_rows": round(st.mean(len(i.table) - header_row_count(i.table) for i in items), 1),
            "mean_text_sentences": round(st.mean(len(i.text_sentences) for i in items), 1),
        }
        report["bm25_recall"][name] = {f"k={k}": retrieval_recall(items, retriever, k) for k in (1, 3, 5)}

    mcq_items = load_subset("finqa", MCQ_SPLIT)
    built, failures = 0, {}
    for item in mcq_items:
        try:
            make_mcq(item, MCQ_SEED)
            built += 1
        except Exception as exc:  # report, don't hide, construction failures
            failures[type(exc).__name__] = failures.get(type(exc).__name__, 0) + 1
    report["mcq"] = {"built": built, "total": len(mcq_items), "failures": failures}

    out = ROOT / "results" / "data_validation.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
