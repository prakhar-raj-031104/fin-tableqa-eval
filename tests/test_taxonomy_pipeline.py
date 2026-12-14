"""Taxonomy rules plus an end-to-end run with a fake backend (no model, no network)."""

import csv

from test_data_retrieval import toy_item

from finqa_eval.backends import Generation
from finqa_eval.mcq import make_mcq, rotate
from finqa_eval.report import build_tables, load_predictions, make_plots, write_error_review
from finqa_eval.retrieval import BM25Retriever
from finqa_eval.runner import ResponseCache, run_condition, run_mcq
from finqa_eval.taxonomy import label_error, operands_in_reasoning


def lab(pred, gold=94.0, **kw):
    base = dict(answer_type="arithmetic", gold=gold, extraction_failed=False, pred_value=pred)
    return label_error(**(base | kw))


def test_taxonomy_rules():
    assert lab(None, extraction_failed=True) == "extraction_failure"
    assert lab(-94.0) == "sign_error"
    assert lab(9400.0) == "scale_error"
    assert lab(0.094) == "scale_error"
    assert lab(94e6) == "scale_error"
    assert lab(96.5) == "rounding_near_miss"
    assert lab(50.0, condition="retrieved", all_gold_retrieved=False) == "retrieval_miss"
    assert (
        lab(50.0, condition="retrieved", all_gold_retrieved=True, operands=[5829, 5735], response="5,829 - 5,735 = 50")
        == "arithmetic_error"
    )
    assert lab(50.0, operands=[5829, 5735], response="5829 - 5779 = 50") == "wrong_operand"
    assert lab(50.0) == "other"
    assert label_error(answer_type="span", gold="abc", extraction_failed=False, pred_value=None) == "span_mismatch"


def test_taxonomy_percent_awareness():
    # gold 0.05 (5%), prediction "-5%": sign error, not scale error
    assert lab(-5.0, gold=0.05, pred_is_percent=True, percent_gold="decimal") == "sign_error"
    assert lab(0.0005, gold=0.05, percent_gold="decimal") == "scale_error"


def test_operands_in_reasoning():
    assert operands_in_reasoning([5829.0, 5735.0], "We take 5,829 and 5,735.") is True
    assert operands_in_reasoning([5829.0, 5735.0], "We take 5,829 only.") is False
    assert operands_in_reasoning([], "anything") is None


class FakeBackend:
    """Answers correctly iff the gold operands are visible in the prompt; counts calls."""

    def __init__(self):
        self.calls = 0

    def generate(self, prompt, *, max_tokens, temperature, seed):
        self.calls += 1
        if "Options:" in prompt:
            text = "Reasoning.\nAnswer: A"
        elif "5,829" in prompt and "5,735" in prompt:
            text = "5,829 - 5,735 = 94\nAnswer: 94"
        elif "5,829" in prompt:
            text = "Only one value.\nAnswer: -94"
        else:
            text = "I do not know."
        return Generation(text, 0.01, len(prompt.split()), 5, "stop")


def test_end_to_end_with_fake_backend(tmp_path):
    items = [toy_item(id=f"T/{i}", meta={"operands": [5829.0, 5735.0], "program": "subtract(5829, 5735)"}) for i in range(6)]
    cfg = {
        "run_name": "t", "raw_dir": str(tmp_path / "raw"), "generation": {"max_tokens": 64, "temperature": 0.0, "seed": 0},
        "retrieval": {"k_rows": 1, "k_sentences": 1}, "mcq": {"seed": 1}, "workers": 2,
    }  # fmt: skip
    out = tmp_path / "pred"
    be = FakeBackend()
    for cond in ("closed_book", "full_context", "retrieved", "oracle", "full_context_rowwise"):
        run_condition(be, "fake", items, cond, cfg, BM25Retriever(), out)
    run_mcq(be, "fake", items, cfg, out)
    assert be.calls == 6 * 5 + 6 * 4
    # second pass is served entirely from cache
    rows = run_condition(be, "fake", items, "full_context", cfg, BM25Retriever(), out)
    assert be.calls == 54 and all(r["correct"] for r in rows)
    # cache is keyed on the prompt: a different prompt for the same id is a miss
    cache = ResponseCache(cfg["raw_dir"], "t", "fake")
    assert cache.get("full_context", "T/0", {"prompt_sha": "zzz", **cfg["generation"]}) is None

    ev, mc = load_predictions(out)
    tables, summary, computed = build_tables(ev, mc, n_boot=100)
    acc = {(a["dataset"], a["condition"]): a for a in computed["accuracy"]}
    assert acc[("finqa", "closed_book")]["acc"] == 0.0
    assert acc[("finqa", "closed_book")]["extraction_failure_rate"] == 1.0  # reported, not silently "wrong"
    assert acc[("finqa", "full_context")]["acc"] == 1.0 and acc[("finqa", "oracle")]["acc"] == 1.0
    assert computed["retrieval"][0]["recall"][0] == 1.0
    pos = computed["positional"]["fake"]
    assert pos["acc_by_gold_position"]["A"]["acc"] == 1.0 and pos["permutation_avg_acc"]["acc"] == 0.25
    for name in ("accuracy_finqa", "extraction_failures", "retrieval_recall", "mcnemar", "serialisation_ablation",
                 "error_taxonomy", "positional_bias"):  # fmt: skip
        assert name in tables
    assert any(s["metric"] == "accuracy" for s in summary)
    assert len(make_plots(computed, tmp_path / "plots")) == 4

    review = tmp_path / "error_review.csv"
    assert write_error_review(ev, review) is False or review.exists()
    review.write_text("model,manual_label\nfake,mine\n")
    assert write_error_review(ev, review) is False  # never clobbers manual labels
    assert "mine" in review.read_text()
    assert write_error_review(ev, review, force=True) is True
    with open(review, newline="") as f:
        rows = list(csv.DictReader(f))
    assert all(r["manual_label"] == "" for r in rows)


def test_mcq_prompt_gold_letter_follows_rotation():
    item = toy_item(meta={"program": "subtract(5829, 5735)"})
    mcq = make_mcq(item, seed=3)
    for r in range(4):
        assert [mcq.options[i] for i in rotate(mcq.base, r)][r] == mcq.options[0]
