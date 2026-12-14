import pytest

from finqa_eval.scoring import extract_answer, normalize_span, numeric_match, parse_number, score_answer


@pytest.mark.parametrize(
    ("text", "value", "pct", "scale"),
    [
        ("Answer: 1,234.5", 1234.5, False, None),
        ("Answer: $1,234", 1234.0, False, None),
        ("Answer: 12.5%", 12.5, True, None),
        ("Answer: 12.5 percent", 12.5, True, None),
        ("Answer: (123)", -123.0, False, None),
        ("Answer: $(1,200.50)", -1200.5, False, None),
        ("Answer: -$45", -45.0, False, None),
        ("Answer: $-45", -45.0, False, None),
        ("Answer: −7.2", -7.2, False, None),
        ("Answer: 3.2 million", 3.2, False, 1e6),
        ("Answer: $4.1 billion", 4.1, False, 1e9),
        ("Answer: 250 thousand", 250.0, False, 1e3),
        ("Answer: 5.2m", 5.2, False, 1e6),
        ("Answer: $3bn", 3.0, False, 1e9),
        ("**Answer:** 94", 94.0, False, None),
        ("Answer: 5829 - 5735 = 94", 94.0, False, None),
        ("Final answer: .5", 0.5, False, None),
    ],
)
def test_extract_numbers(text, value, pct, scale):
    ext = extract_answer("Some reasoning with 99 in it.\n" + text)
    assert ext.found and ext.value == pytest.approx(value)
    assert ext.is_percent is pct
    assert ext.scale_mult == scale


def test_detached_single_letter_is_not_a_scale():
    assert parse_number("94 m").scale_mult is None
    assert parse_number("94 more").scale_mult is None


def test_last_answer_line_wins():
    ext = extract_answer("Answer: 1\nwait, recompute.\nAnswer: 2")
    assert ext.value == 2


def test_missing_answer_line_is_extraction_failure():
    ext = extract_answer("The result is 42.")
    assert not ext.found
    sc = score_answer("The result is 42.", 42.0, "arithmetic")
    assert sc["extraction_failed"] and not sc["correct"]


def test_answer_line_without_number_is_extraction_failure_for_numeric_gold():
    sc = score_answer("Answer: cannot be determined", 42.0, "arithmetic")
    assert sc["extraction_failed"] and not sc["correct"]


def test_numeric_tolerance():
    assert numeric_match(parse_number("100.9"), 100.0)
    assert not numeric_match(parse_number("102"), 100.0)
    assert numeric_match(parse_number("0"), 0.0)
    assert not numeric_match(parse_number("0.5"), 0.0)
    assert not numeric_match(parse_number("-94"), 94.0)


def test_finqa_style_rounding():
    # gold 14.464% written as "14%": outside 1% relative tolerance but a correct rounding
    assert numeric_match(parse_number("14%"), 0.14464, percent_gold="decimal")
    assert numeric_match(parse_number("0.14"), 0.14464)
    assert not numeric_match(parse_number("15%"), 0.14464, percent_gold="decimal")
    assert not numeric_match(parse_number("1"), 1.4)  # one significant digit is not enough


def test_percent_vs_decimal():
    # FinQA: gold stored as decimal fraction
    assert numeric_match(parse_number("5%"), 0.05, percent_gold="decimal")
    assert numeric_match(parse_number("0.05"), 0.05, percent_gold="decimal")
    assert numeric_match(parse_number("5"), 0.05, percent_gold="decimal")
    assert not numeric_match(parse_number("5"), 0.05)  # not a percentage question: x100 is a scale error
    assert not numeric_match(parse_number("0.0005"), 0.05, percent_gold="decimal")
    # TAT-QA: gold stored in percent units
    assert numeric_match(parse_number("25.1%"), 25.1, gold_scale="percent", percent_gold="percent")
    assert numeric_match(parse_number("25.1"), 25.1, gold_scale="percent", percent_gold="percent")
    assert numeric_match(parse_number("0.251"), 25.1, gold_scale="percent", percent_gold="percent")
    assert not numeric_match(parse_number("2510"), 25.1, gold_scale="percent", percent_gold="percent")


def test_scale_words_against_gold_scale():
    assert numeric_match(parse_number("1,496.5"), 1496.5, gold_scale="million")
    assert numeric_match(parse_number("1,496.5 million"), 1496.5, gold_scale="million")
    assert numeric_match(parse_number("1.4965 billion"), 1496.5, gold_scale="million")
    assert numeric_match(parse_number("1,496,500,000"), 1496.5, gold_scale="million")
    assert not numeric_match(parse_number("1,496.5 thousand"), 1496.5, gold_scale="million")


def test_yes_no():
    assert score_answer("Answer: Yes", "yes", "yes_no")["correct"]
    assert not score_answer("Answer: no.", "yes", "yes_no")["correct"]
    assert score_answer("Answer: 12", "yes", "yes_no")["extraction_failed"]


def test_span_matching():
    assert normalize_span("The Fixed-Price type.") == "fixed-price type"
    assert score_answer("Answer: the fixed-price type", "Fixed-price type", "span")["correct"]
    assert not score_answer("Answer: cost-plus type", "Fixed-price type", "span")["correct"]
    assert score_answer("Answer: 1496.5", "$1,496.5", "span", gold_scale="million")["correct"]
    assert score_answer("Answer: $85.1 million", "$85.1 million", "span", gold_scale="million")["correct"]
    assert score_answer("Answer: 85.1", "$85.1 million", "span", gold_scale="million")["correct"]
    assert not score_answer("Answer: 86.9", "$85.1 million", "span", gold_scale="million")["correct"]
