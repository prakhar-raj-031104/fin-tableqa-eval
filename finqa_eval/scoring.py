"""Answer extraction and matching.

Extraction failures are reported separately from wrong answers everywhere.
"""

from __future__ import annotations

import re
import string
from dataclasses import dataclass

SCALE_WORDS = {
    "thousand": 1e3, "thousands": 1e3, "k": 1e3,
    "million": 1e6, "millions": 1e6, "m": 1e6, "mm": 1e6, "mn": 1e6,
    "billion": 1e9, "billions": 1e9, "bn": 1e9, "b": 1e9,
    "trillion": 1e12, "trillions": 1e12,
}  # fmt: skip
GOLD_SCALE = {"thousand": 1e3, "million": 1e6, "billion": 1e9}

_ANSWER_RE = re.compile(r"answer\s*(?:is)?\s*[:：]\s*(.*)", re.IGNORECASE)
_NUMBER_RE = re.compile(
    r"(?P<open>\()?\s*(?P<sign>[-−–])?\s*[$€£]?\s*(?P<sign2>[-−–])?\s*"
    r"(?P<num>\d[\d,]*\.?\d*|\.\d+)\s*"
    r"(?P<pct1>%)?\s*"
    r"(?:(?P<word>thousands?|millions?|billions?|trillions?)\b|(?P<abbr>bn|mm|mn|k|m|b)\b)?\s*"
    r"(?P<pct2>%|percent\b|per cent\b)?\s*(?P<close>\))?",
    re.IGNORECASE,
)


@dataclass
class Extraction:
    """Parsed final answer of a model response."""

    found: bool  # an "Answer:" line exists and is non-empty
    raw: str = ""  # text after the last "Answer:"
    value: float | None = None  # number as written (before percent/scale handling)
    is_percent: bool = False
    scale_mult: float | None = None  # multiplier of an explicit scale word, if any
    decimals: int = 0  # decimals in the written number (for rounding-aware matching)
    sig_digits: int = 0

    @property
    def has_number(self) -> bool:
        return self.value is not None


def parse_number(text: str) -> Extraction:
    """Parse the first number in ``text`` with sign, %, parentheses and scale words."""
    text = text.strip()
    if "=" in text:  # "5829 - 5735 = 94" -> keep the result side
        text = text.rsplit("=", 1)[1].strip()
    for m in _NUMBER_RE.finditer(text):
        num = m.group("num").replace(",", "")
        try:
            value = float(num)
        except ValueError:
            continue
        negative = bool(m.group("sign") or m.group("sign2"))
        if m.group("open") and m.group("close") and not negative:
            negative = True  # accounting-style (123) == -123
        if m.group("abbr") and m.start("abbr") != m.end("num") and not m.group("pct1"):
            # single-letter abbreviations only count when attached to the number ("5.2m")
            scale = None
        else:
            scale = SCALE_WORDS.get((m.group("word") or m.group("abbr") or "").lower())
        decimals = len(num.split(".")[1]) if "." in num else 0
        sig = len(num.replace(".", "").lstrip("0")) or 1
        return Extraction(
            found=True, raw=text, value=-value if negative else value,
            is_percent=bool(m.group("pct1") or m.group("pct2")), scale_mult=scale,
            decimals=decimals, sig_digits=sig,
        )  # fmt: skip
    return Extraction(found=bool(text), raw=text)


def extract_answer(response: str) -> Extraction:
    """Extract the final answer from the last ``Answer:`` line of ``response``."""
    last = None
    for line in response.splitlines():
        cleaned = line.replace("*", "").replace("`", "").replace("#", "").strip()
        m = _ANSWER_RE.search(cleaned)
        if m and m.group(1).strip():
            last = m.group(1).strip()
    if last is None:
        return Extraction(found=False)
    last = last.strip().rstrip(".").strip().strip('"').strip()
    ext = parse_number(last)
    ext.raw = last
    ext.found = bool(last)
    return ext


def _close(value: float, factor: float, gold: float, tol: float, decimals: int, sig: int) -> bool:
    """``value * factor`` vs ``gold``: relative tolerance, or gold rounds to the written value."""
    pred = value * factor
    if gold == 0:
        return abs(pred) <= 1e-9
    if abs(pred - gold) / abs(gold) <= tol:
        return True
    # FinQA-style rounding: "14%" is right for 14.464%. Needs >= 2 significant digits so
    # that a bare "1" does not match 1.4.
    return sig >= 2 and factor != 0 and round(gold / factor, decimals) == value


def numeric_match(
    ext: Extraction,
    gold: float,
    *,
    gold_scale: str = "",
    percent_gold: str | None = None,
    tol: float = 1e-2,
) -> bool:
    """Whether an extracted number matches ``gold``.

    Percent rule: a prediction written with ``%`` may match gold either as written or
    divided by 100. A prediction without ``%`` matches gold as written; additionally, if
    gold is a percentage stored as a decimal fraction (``percent_gold="decimal"``, FinQA)
    it may match gold*100, and if gold is stored in percent units
    (``percent_gold="percent"``, TAT-QA) it may match gold/100.

    Scale rule: if gold has a scale (TAT-QA) and the prediction states a scale word, the
    scaled values must agree. If the prediction states no scale word it may match either
    the table-unit value or the fully expanded value.
    """
    if ext.value is None:
        return False
    v, d, s = ext.value, ext.decimals, ext.sig_digits
    gmult = GOLD_SCALE.get(gold_scale)
    if ext.scale_mult and gmult:
        return _close(v, ext.scale_mult, gold * gmult, tol, d, s)
    factors = [1.0]
    if ext.scale_mult:
        factors.append(ext.scale_mult)
    if ext.is_percent:
        factors.append(0.01)
    golds = [gold]
    if gmult:
        golds.append(gold * gmult)
    if not ext.is_percent:
        if percent_gold == "decimal":
            golds.append(gold * 100)
        elif percent_gold == "percent":
            golds.append(gold / 100)
    return any(_close(v, f, g, tol, d, s) for f in factors for g in golds)


_ARTICLES = re.compile(r"\b(a|an|the)\b")
_PUNCT = str.maketrans("", "", "".join(c for c in string.punctuation if c not in ".%$-"))


def normalize_span(text: str) -> str:
    """TAT-QA/SQuAD-style normalisation: lowercase, drop punctuation and articles."""
    text = text.lower().translate(_PUNCT)
    text = _ARTICLES.sub(" ", text)
    return " ".join(text.split()).strip(" .")


def _is_numeric_span(text: str) -> bool:
    m = _NUMBER_RE.fullmatch(text.strip())
    return bool(m)


def score_answer(
    response: str,
    gold: float | str,
    answer_type: str,
    *,
    gold_scale: str = "",
    percent_gold: str | None = None,
    tol: float = 1e-2,
) -> dict:
    """Score one response. Returns extraction details, ``correct`` and ``extraction_failed``."""
    ext = extract_answer(response)
    out = {
        "extracted_raw": ext.raw, "pred_value": ext.value, "pred_is_percent": ext.is_percent,
        "pred_scale_mult": ext.scale_mult, "extraction_failed": False, "correct": False,
    }  # fmt: skip
    if not ext.found:
        out["extraction_failed"] = True
        return out
    if answer_type == "arithmetic":
        if ext.value is None:
            out["extraction_failed"] = True
            return out
        out["correct"] = numeric_match(ext, float(gold), gold_scale=gold_scale, percent_gold=percent_gold, tol=tol)
    elif answer_type == "yes_no":
        first = normalize_span(ext.raw).split(" ")[0] if ext.raw else ""
        if first not in ("yes", "no"):
            out["extraction_failed"] = True
            return out
        out["correct"] = first == str(gold).lower()
    else:  # span
        gold_s = str(gold)
        if _is_numeric_span(gold_s) and ext.value is not None:
            g = parse_number(gold_s)
            gscale = gold_scale if gold_scale in GOLD_SCALE and not g.scale_mult else ""
            gval = (g.value or 0.0) * (g.scale_mult or 1.0)
            pg = "percent" if (g.is_percent or gold_scale == "percent") else None
            out["correct"] = numeric_match(ext, gval, gold_scale=gscale, percent_gold=pg, tol=tol)
            if g.scale_mult and not out["correct"] and not ext.scale_mult:
                out["correct"] = numeric_match(ext, g.value or 0.0, percent_gold=pg, tol=tol)
        else:
            out["correct"] = normalize_span(ext.raw) == normalize_span(gold_s)
    return out
