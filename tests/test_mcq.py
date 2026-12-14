import random

import pytest

from finqa_eval.data import Item
from finqa_eval.mcq import (
    alt_operation_values,
    extract_letter,
    make_distractors,
    make_mcq,
    positional_metrics,
    rotate,
)

GOLDS = [94.0, 0.14464, -12.6, 0.0, 1.0, 1e6, 0.001, -0.5, 100.0, 3.3333]


def _item(gold: float, program: str = "", pct: bool = False) -> Item:
    return Item("x/1", "finqa", "q?", [["", "a"], ["r", "1"]], ["s"], gold, "arithmetic", "", {"table_rows": [1], "sentences": []},
                {"program": program, "percent_gold": "decimal" if pct else None})  # fmt: skip


@pytest.mark.parametrize("gold", GOLDS)
def test_distractors_distinct_and_never_gold(gold):
    for seed in range(50):
        vals, kinds = make_distractors(gold, random.Random(seed), "subtract(5829, 5735)")
        assert len(vals) == 3 and len(kinds) == 3
        allv = [gold, *vals]
        for i in range(4):
            for j in range(i + 1, 4):
                denom = max(abs(allv[i]), abs(allv[j]))
                assert denom > 0 and abs(allv[i] - allv[j]) / denom > 1e-2


def test_distractor_kinds():
    vals, kinds = make_distractors(94.0, random.Random(0))
    assert kinds[0] == "scale" and kinds[1] == "sign"
    assert vals[1] == -94.0
    assert any(vals[0] == pytest.approx(v) for v in (9400.0, 0.94))
    assert kinds[2] == "perturb" and 0.10 <= abs(vals[2] / 94.0 - 1) <= 0.30


def test_alt_operation():
    alts = alt_operation_values("subtract(5829, 5735)", 94.0)
    assert sorted(alts) == sorted([5829 + 5735, 5829 * 5735, 5829 / 5735])
    assert alt_operation_values("subtract(5829, 5735), divide(#0, 5735)", 0.016) == []


@pytest.mark.parametrize("gold", GOLDS)
def test_make_mcq_options_distinct_and_deterministic(gold):
    a = make_mcq(_item(gold, pct=abs(gold) < 1), seed=13)
    b = make_mcq(_item(gold, pct=abs(gold) < 1), seed=13)
    assert a == b
    assert len(set(a.options)) == 4
    assert a.kinds[0] == "gold" and a.base[0] == 0 and sorted(a.base) == [0, 1, 2, 3]


def test_rotation_logic():
    base = [0, 2, 3, 1]
    seen_at = {i: set() for i in range(4)}
    for r in range(4):
        arr = rotate(base, r)
        assert sorted(arr) == [0, 1, 2, 3]
        assert arr[r] == 0  # gold sits at position r
        for pos, opt in enumerate(arr):
            seen_at[opt].add(pos)
    assert all(v == {0, 1, 2, 3} for v in seen_at.values())  # every option visits every position
    assert rotate(base, 0) == base
    assert rotate(base, 1) == [1, 0, 2, 3]


def test_extract_letter():
    assert extract_letter("blah\nAnswer: B") == "B"
    assert extract_letter("**Answer:** (c)") == "C"
    assert extract_letter("Answer: A\nAnswer: D") == "D"
    assert extract_letter("I think it is B") is None
    assert extract_letter("Answer: 94") is None


def _records(policy):
    recs = []
    for i in range(40):
        base = [0, 1, 2, 3]
        for r in range(4):
            arr = rotate(base, r)
            letter = policy(i, r, arr)
            recs.append({"id": str(i), "rotation": r, "picked_letter": letter,
                         "picked_option": arr["ABCD".index(letter)] if letter else None})  # fmt: skip
    return recs


def test_positional_metrics_always_a():
    m = positional_metrics(_records(lambda i, r, arr: "A"), n_boot=100)
    assert m["acc_by_gold_position"]["A"]["acc"] == 1.0
    assert m["acc_by_gold_position"]["B"]["acc"] == 0.0
    assert m["permutation_avg_acc"]["acc"] == 0.25
    assert m["consistency"]["rate"] == 0.0
    assert m["pick_counts"] == {"A": 160, "B": 0, "C": 0, "D": 0}
    assert m["chi2_picks"]["p_value"] < 1e-10


def test_positional_metrics_perfect_and_unbiased():
    m = positional_metrics(_records(lambda i, r, arr: "ABCD"[arr.index(0)]), n_boot=100)
    assert m["permutation_avg_acc"]["acc"] == 1.0
    assert m["consistency"]["rate"] == 1.0
    assert m["pick_counts"] == {"A": 40, "B": 40, "C": 40, "D": 40}
    assert m["chi2_picks"]["p_value"] == pytest.approx(1.0)


def test_positional_metrics_extraction_failures():
    m = positional_metrics(_records(lambda i, r, arr: None if r == 0 else "ABCD"[arr.index(0)]), n_boot=100)
    assert m["extraction_failure_rate"] == 0.25
    assert m["acc_by_gold_position"]["A"]["acc"] == 0.0
    assert m["consistency"]["n"] == 0
