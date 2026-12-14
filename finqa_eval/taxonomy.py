"""Rule-based error taxonomy for wrong answers.

Labels are assigned by the first matching rule, in the order of ``LABELS``. They are
heuristics about the *final number* and the *visible reasoning text*; they are not a
substitute for manual review (see ``results/error_review.csv``).
"""

from __future__ import annotations

from .data import numbers_in
from .scoring import GOLD_SCALE

LABELS = (
    "extraction_failure",
    "sign_error",
    "scale_error",
    "rounding_near_miss",
    "retrieval_miss",
    "wrong_operand",
    "arithmetic_error",
    "span_mismatch",
    "other",
)
SCALE_FACTORS = (100.0, 1000.0, 1e6)
NEAR_MISS_TOL = 0.05


def _rel_close(a: float, b: float, tol: float) -> bool:
    if b == 0:
        return abs(a) <= 1e-9
    return abs(a - b) / abs(b) <= tol


def _gold_candidates(gold: float, gold_scale: str, percent_gold: str | None) -> list[float]:
    cands = [gold]
    if gold_scale in GOLD_SCALE:
        cands.append(gold * GOLD_SCALE[gold_scale])
    if percent_gold == "decimal":
        cands.append(gold * 100)
    elif percent_gold == "percent":
        cands.append(gold / 100)
    return cands


def _pred_candidates(value: float, is_percent: bool, scale_mult: float | None) -> list[float]:
    cands = [value]
    if scale_mult:
        cands.append(value * scale_mult)
    if is_percent:
        cands.append(value / 100)
    return cands


def operands_in_reasoning(operands: list[float], reasoning: str, tol: float = 1e-4) -> bool | None:
    """Whether every gold operand value appears (as a number) in the reasoning text.

    Returns ``None`` when there are no known gold operands.
    """
    if not operands:
        return None
    seen = numbers_in(reasoning)
    return all(any(_rel_close(s, abs(op), tol) for s in seen) for op in operands)


def label_error(
    *,
    answer_type: str,
    gold: float | str,
    extraction_failed: bool,
    pred_value: float | None,
    pred_is_percent: bool = False,
    pred_scale_mult: float | None = None,
    response: str = "",
    gold_scale: str = "",
    percent_gold: str | None = None,
    operands: list[float] | None = None,
    condition: str = "",
    all_gold_retrieved: bool | None = None,
    tol: float = 1e-2,
) -> str:
    """Label one *wrong* answer. Call only for items scored incorrect."""
    if extraction_failed:
        return "extraction_failure"
    numeric = answer_type == "arithmetic" and pred_value is not None and not isinstance(gold, str)
    if numeric:
        golds = _gold_candidates(float(gold), gold_scale, percent_gold)  # type: ignore[arg-type]
        preds = _pred_candidates(pred_value, pred_is_percent, pred_scale_mult)  # type: ignore[arg-type]
        pairs = [(p, g) for p in preds for g in golds if g != 0]
        if any(_rel_close(p, -g, tol) for p, g in pairs):
            return "sign_error"
        for f in SCALE_FACTORS:
            if any(_rel_close(abs(p), abs(g) * f, tol) or _rel_close(abs(p) * f, abs(g), tol) for p, g in pairs):
                return "scale_error"
        if any(_rel_close(p, g, NEAR_MISS_TOL) for p, g in pairs):
            return "rounding_near_miss"
    if condition == "retrieved" and all_gold_retrieved is False:
        return "retrieval_miss"
    if numeric:
        has_ops = operands_in_reasoning(operands or [], response)
        if has_ops is True:
            return "arithmetic_error"
        if has_ops is False:
            return "wrong_operand"
        return "other"
    if answer_type == "span":
        return "span_mismatch"
    return "other"
