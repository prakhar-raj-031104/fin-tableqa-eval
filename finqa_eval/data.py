"""Dataset loading and normalisation for FinQA and TAT-QA.

Both datasets are mapped onto one :class:`Item` schema. The loaders were written
against the JSON actually published in the official repositories (see
``docs/SCHEMA.md``), not against the papers' descriptions.
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

FINQA_FILE = "raw/finqa/test.json"
TATQA_FILE = "raw/tatqa/tatqa_dataset_dev.json"
TATQA_ANSWER_TYPES = ("arithmetic", "span")

_NUM_RE = re.compile(r"\d[\d,]*\.?\d*")


@dataclass
class Item:
    """One question in the unified schema."""

    id: str
    dataset: str  # "finqa" | "tatqa"
    question: str
    table: list[list[str]]
    text_sentences: list[str]
    gold_answer: float | str
    answer_type: str  # finqa: arithmetic | yes_no ; tatqa: arithmetic | span
    scale: str  # "", thousand, million, billion, percent (TAT-QA only; FinQA has no scale field)
    gold_evidence: dict[str, list[int]]  # {"table_rows": [...], "sentences": [...]}
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def numbers_in(text: str) -> list[float]:
    """All unsigned numbers appearing in ``text`` (commas stripped)."""
    out = []
    for m in _NUM_RE.findall(text):
        try:
            out.append(float(m.replace(",", "")))
        except ValueError:
            continue
    return out


def finqa_program_operands(program: str) -> list[float]:
    """Literal numeric operands of a FinQA program (skips ``#n`` refs and ``const_*``)."""
    ops: list[float] = []
    for arg in re.findall(r"[(,]\s*([^(),]+?)\s*(?=[,)])", program):
        if arg.startswith("#") or arg.startswith("const_"):
            continue
        try:
            ops.append(float(arg.replace(",", "").replace("%", "").replace("$", "")))
        except ValueError:
            continue
    return ops


def _finqa_item(ex: dict[str, Any]) -> Item:
    qa = ex["qa"]
    text = list(ex["pre_text"]) + list(ex["post_text"])
    rows: list[int] = []
    sents: list[int] = []
    for key in qa.get("gold_inds", {}):
        kind, idx = key.rsplit("_", 1)
        (rows if kind == "table" else sents).append(int(idx))
    exe = qa["exe_ans"]
    answer_type = "yes_no" if isinstance(exe, str) else "arithmetic"
    # exe_ans stores percentages as decimal fractions (answer "14%" -> 0.14464). We flag
    # such items so that a prediction of 14.46 can be matched against 0.1446.
    is_pct = "%" in qa.get("answer", "") or "percent" in qa["question"].lower()
    return Item(
        id=ex["id"],
        dataset="finqa",
        question=qa["question"],
        table=[[str(c) for c in row] for row in ex["table"]],
        text_sentences=text,
        gold_answer=exe if isinstance(exe, str) else float(exe),
        answer_type=answer_type,
        scale="",
        gold_evidence={"table_rows": sorted(rows), "sentences": sorted(sents)},
        meta={
            "program": qa.get("program", ""),
            "answer_str": qa.get("answer", ""),
            "percent_gold": "decimal" if (is_pct and answer_type == "arithmetic") else None,
            "operands": finqa_program_operands(qa.get("program", "")),
            "evidence_source": "annotated",
            "n_pre_text": len(ex["pre_text"]),
        },
    )


def load_finqa(path: str | Path) -> list[Item]:
    """Load the official FinQA ``test.json``."""
    with open(path, encoding="utf-8") as f:
        return [_finqa_item(ex) for ex in json.load(f)]


def _derive_tatqa_rows(table: list[list[str]], q: dict[str, Any]) -> list[int]:
    """Heuristic gold table rows for TAT-QA (which annotates paragraphs but not cells).

    A row counts as evidence when it contains a number used in the derivation
    (arithmetic) or the answer string / its number (span). Header rows are excluded.
    """
    if "table" not in q["answer_from"]:
        return []
    if q["answer_type"] == "arithmetic":
        targets = set(numbers_in(q["derivation"]))
        strings: list[str] = []
    else:
        strings = [str(a).strip().lower() for a in q["answer"]]
        targets = {n for s in strings for n in numbers_in(s)}
    rows = []
    for i, row in enumerate(table):
        cells = [c.strip().lower() for c in row]
        row_nums = {n for c in cells for n in numbers_in(c)}
        if (targets & row_nums) or any(s and s in cells for s in strings):
            rows.append(i)
    return rows


def _tatqa_items(doc: dict[str, Any]) -> list[Item]:
    table = [[str(c) for c in row] for row in doc["table"]["table"]]
    paras = sorted(doc["paragraphs"], key=lambda p: p["order"])
    order_to_idx = {str(p["order"]): i for i, p in enumerate(paras)}
    text = [p["text"] for p in paras]
    items = []
    for q in doc["questions"]:
        if q["answer_type"] not in TATQA_ANSWER_TYPES:
            continue
        if q["answer_type"] == "arithmetic":
            gold: float | str = float(q["answer"])
        else:
            gold = " ".join(str(a) for a in q["answer"])
        sents = sorted(order_to_idx[o] for o in q.get("rel_paragraphs", []) if o in order_to_idx)
        items.append(
            Item(
                id=q["uid"],
                dataset="tatqa",
                question=q["question"],
                table=table,
                text_sentences=text,
                gold_answer=gold,
                answer_type=q["answer_type"],
                scale=q.get("scale", ""),
                gold_evidence={"table_rows": _derive_tatqa_rows(table, q), "sentences": sents},
                meta={
                    "derivation": q.get("derivation", ""),
                    "answer_from": q["answer_from"],
                    "percent_gold": "percent" if q.get("scale") == "percent" else None,
                    "operands": numbers_in(q.get("derivation", "")),
                    "evidence_source": "paragraphs annotated; table rows derived heuristically",
                },
            )
        )
    return items


def load_tatqa(path: str | Path) -> list[Item]:
    """Load the official TAT-QA dev set, keeping arithmetic and span questions."""
    with open(path, encoding="utf-8") as f:
        docs = json.load(f)
    return [it for doc in docs for it in _tatqa_items(doc)]


def sample_ids(items: list[Item], n: int, seed: int) -> list[str]:
    """Deterministic subset: sort ids, then sample with ``random.Random(seed)``."""
    ids = sorted(it.id for it in items)
    if n >= len(ids):
        return ids
    return sorted(random.Random(seed).sample(ids, n))


def save_split(path: str | Path, dataset: str, ids: list[str], seed: int, source: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"dataset": dataset, "seed": seed, "n": len(ids), "source": source, "ids": ids}, f, indent=1)


def load_split_ids(path: str | Path) -> list[str]:
    with open(path, encoding="utf-8") as f:
        return list(json.load(f)["ids"])


def load_dataset(name: str, data_dir: str | Path = "data") -> list[Item]:
    data_dir = Path(data_dir)
    if name == "finqa":
        return load_finqa(data_dir / FINQA_FILE)
    if name == "tatqa":
        return load_tatqa(data_dir / TATQA_FILE)
    raise ValueError(f"unknown dataset {name!r}")


def load_subset(name: str, split_file: str | Path, data_dir: str | Path = "data") -> list[Item]:
    """Items of ``name`` restricted to (and ordered by) the ids in ``split_file``."""
    by_id = {it.id: it for it in load_dataset(name, data_dir)}
    ids = load_split_ids(split_file)
    missing = [i for i in ids if i not in by_id]
    if missing:
        raise KeyError(f"{len(missing)} split ids missing from {name} data, e.g. {missing[:3]}")
    return [by_id[i] for i in ids]


def header_row_count(table: list[list[str]]) -> int:
    """Number of leading header rows.

    Row 0 is always a header; further leading rows whose first cell is empty are
    treated as continuation headers (common in TAT-QA), capped at 3.
    """
    n = 1
    while n < min(3, len(table) - 1) and table[n] and not table[n][0].strip() and not table[0][0].strip():
        n += 1
    return n
