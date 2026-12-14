"""Multiple-choice construction and positional-bias metrics (behavioural study)."""

from __future__ import annotations

import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any

from .data import Item
from .stats import bootstrap_ci, chi_square_uniform, cluster_bootstrap_ci

LETTERS = "ABCD"
_OPS = {
    "add": lambda a, b: a + b,
    "subtract": lambda a, b: a - b,
    "multiply": lambda a, b: a * b,
    "divide": lambda a, b: a / b if b else None,
}
_SINGLE_OP_RE = re.compile(r"^\s*(add|subtract|multiply|divide)\(\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*\)\s*$")
_LETTER_RE = re.compile(r"answer\s*(?:is)?\s*[:：]\s*\(?\s*([A-Da-d])\b")


@dataclass
class MCQ:
    id: str
    values: list[float]  # index 0 is gold, 1..3 distractors
    kinds: list[str]  # "gold", "scale", "sign", "alt_op" | "perturb"
    options: list[str]  # display strings aligned with ``values``
    base: list[int]  # arrangement at rotation 0: option index at each letter position (gold first)


def format_value(x: float, as_percent: bool) -> str:
    """Display a number with 4 significant digits (at least 2 decimals kept for small values)."""
    v = x * 100 if as_percent else x
    s = f"{v:,.2f}" if abs(v) >= 100 else f"{float(f'{v:.4g}'):,.6f}".rstrip("0").rstrip(".")
    if s in ("-0", ""):
        s = "0"
    return s + ("%" if as_percent else "")


def _distinct(v: float, others: list[float], tol: float) -> bool:
    for o in others:
        scale = max(abs(o), abs(v))
        if scale == 0 or abs(v - o) / scale <= tol:
            return False
    return True


def alt_operation_values(program: str, gold: float, tol: float = 1e-2) -> list[float]:
    """Results of the other basic operations on the operands of a single-step program."""
    m = _SINGLE_OP_RE.match(program or "")
    if not m:
        return []
    a, b = float(m.group(2)), float(m.group(3))
    out = []
    for name, fn in _OPS.items():
        if name == m.group(1):
            continue
        v = fn(a, b)
        if v is not None and _distinct(v, [gold], tol):
            out.append(float(v))
    return out


def make_distractors(gold: float, rng: random.Random, program: str = "", tol: float = 1e-2) -> tuple[list[float], list[str]]:
    """Three distractors: scale error, sign flip, and alt-operation or +/-10-30% perturbation.

    Guaranteed pairwise distinct and distinct from gold beyond ``tol`` (relative). When a
    rule cannot produce a valid value (e.g. sign flip of 0) a perturbation is used instead.
    """
    chosen: list[float] = []
    kinds: list[str] = []

    def perturb() -> float:
        base = gold if gold != 0 else 1.0
        for _ in range(200):
            v = base * (1 + rng.choice((-1, 1)) * rng.uniform(0.10, 0.30))
            if _distinct(v, [gold, *chosen], tol):
                return v
            base = base * 1.5 if gold == 0 else base
        raise RuntimeError("could not build a distinct distractor")

    def add(candidates: list[float], kind: str) -> None:
        for v in candidates:
            if _distinct(v, [gold, *chosen], tol):
                chosen.append(v)
                kinds.append(kind)
                return
        chosen.append(perturb())
        kinds.append("perturb")

    scale_first = rng.choice((100.0, 0.01))
    add([gold * scale_first, gold / scale_first], "scale")
    add([-gold], "sign")
    alts = alt_operation_values(program, gold, tol)
    rng.shuffle(alts)
    if alts and rng.random() < 0.5:
        add(alts, "alt_op")
    else:
        chosen.append(perturb())
        kinds.append("perturb")
    return chosen, kinds


def make_mcq(item: Item, seed: int, tol: float = 1e-2) -> MCQ:
    """Build a 4-option MCQ for a numeric FinQA item (deterministic in ``seed`` and item id)."""
    if isinstance(item.gold_answer, str):
        raise ValueError("MCQ needs a numeric gold answer")
    rng = random.Random(f"{seed}:{item.id}")
    gold = float(item.gold_answer)
    as_pct = item.meta.get("percent_gold") == "decimal" and abs(gold) < 10
    for _ in range(20):
        dvals, dkinds = make_distractors(gold, rng, item.meta.get("program", ""), tol)
        values = [gold, *dvals]
        options = [format_value(v, as_pct) for v in values]
        if len(set(options)) == 4:  # also distinct after rounding for display
            break
    else:
        raise RuntimeError(f"could not build distinct options for {item.id}")
    order = [1, 2, 3]
    rng.shuffle(order)
    return MCQ(id=item.id, values=values, kinds=["gold", *dkinds], options=options, base=[0, *order])


def rotate(base: list[int], r: int) -> list[int]:
    """Cyclic rotation ``r``: option index shown at each letter position; gold sits at position ``r``."""
    n = len(base)
    return [base[(p - r) % n] for p in range(n)]


def extract_letter(response: str) -> str | None:
    """Letter from the last ``Answer: <letter>`` line, or ``None``."""
    last = None
    for line in response.splitlines():
        m = _LETTER_RE.search(line.replace("*", "").replace("`", "").lower())
        if m:
            last = m.group(1).upper()
    return last


def positional_metrics(records: list[dict[str, Any]], n_boot: int = 2000, seed: int = 0) -> dict[str, Any]:
    """Positional-bias metrics from per-(item, rotation) records.

    Each record needs ``id``, ``rotation`` (= gold position 0..3), ``picked_letter``
    (or ``None``) and ``picked_option`` (underlying option index or ``None``).
    Extraction failures count as incorrect in accuracies and are excluded from
    pick distributions; their rate is reported.
    """
    by_item: dict[str, dict[int, dict[str, Any]]] = defaultdict(dict)
    for r in records:
        by_item[r["id"]][r["rotation"]] = r
    n_calls = len(records)
    fails = sum(1 for r in records if r["picked_letter"] is None)
    acc_by_pos = {}
    for pos in range(4):
        vals = [float(r["picked_option"] == 0) for r in records if r["rotation"] == pos]
        acc_by_pos[LETTERS[pos]] = dict(zip(("acc", "lo", "hi"), bootstrap_ci(vals, n_boot, seed=seed), strict=True)) | {
            "n": len(vals)
        }
    clusters = [[float(r["picked_option"] == 0) for r in rots.values()] for rots in by_item.values()]
    perm = cluster_bootstrap_ci(clusters, n_boot, seed=seed)
    complete = [rots for rots in by_item.values() if len(rots) == 4 and all(r["picked_letter"] for r in rots.values())]
    consistent = [float(len({r["picked_option"] for r in rots.values()}) == 1) for rots in complete]
    all_correct = [float(all(r["picked_option"] == 0 for r in rots.values())) for rots in by_item.values()]
    picks = Counter(r["picked_letter"] for r in records if r["picked_letter"])
    wrong = Counter(r["picked_letter"] for r in records if r["picked_letter"] and r["picked_option"] != 0)
    pick_counts = [picks.get(x, 0) for x in LETTERS]
    wrong_counts = [wrong.get(x, 0) for x in LETTERS]
    return {
        "n_items": len(by_item),
        "n_calls": n_calls,
        "extraction_failure_rate": fails / n_calls if n_calls else float("nan"),
        "acc_by_gold_position": acc_by_pos,
        "permutation_avg_acc": dict(zip(("acc", "lo", "hi"), perm, strict=True)),
        "consistency": dict(zip(("rate", "lo", "hi"), bootstrap_ci(consistent, n_boot, seed=seed), strict=True))
        | {"n": len(consistent)},
        "all_rotations_correct": dict(zip(("rate", "lo", "hi"), bootstrap_ci(all_correct, n_boot, seed=seed), strict=True)),
        "pick_counts": dict(zip(LETTERS, pick_counts, strict=True)),
        "pick_counts_when_wrong": dict(zip(LETTERS, wrong_counts, strict=True)),
        "chi2_picks": chi_square_uniform(pick_counts),
        "chi2_picks_when_wrong": chi_square_uniform(wrong_counts),
    }
