"""Prompt construction. Templates live in ``prompts/*.txt`` and are versioned by filename."""

from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path

from .data import Item, header_row_count
from .retrieval import Retrieved, row_to_text

PROMPT_DIR = Path(__file__).resolve().parent.parent / "prompts"
PROMPT_VERSION = "v1"
CONDITIONS = ("closed_book", "full_context", "retrieved", "oracle", "full_context_rowwise")


@lru_cache
def load_template(name: str, version: str = PROMPT_VERSION) -> str:
    return (PROMPT_DIR / f"{name}_{version}.txt").read_text(encoding="utf-8")


def template_hash(name: str, version: str = PROMPT_VERSION) -> str:
    return hashlib.sha256(load_template(name, version).encode()).hexdigest()[:12]


def _clean(cell: str) -> str:
    return cell.replace("|", "/").replace("\n", " ").strip()


def table_markdown(table: list[list[str]], rows: list[int] | None = None) -> str:
    """Markdown table; with ``rows`` only header rows plus those body rows are kept."""
    if not table:
        return ""
    n_head = header_row_count(table)
    keep = list(range(len(table))) if rows is None else sorted(set(range(n_head)) | set(rows))
    width = max(len(table[i]) for i in keep)
    lines = []
    for j, i in enumerate(keep):
        cells = [_clean(c) for c in table[i]] + [""] * (width - len(table[i]))
        lines.append("| " + " | ".join(cells) + " |")
        if j == 0:
            lines.append("|" + " --- |" * width)
    return "\n".join(lines)


def table_rowwise(table: list[list[str]], rows: list[int] | None = None) -> str:
    """Row-wise linearisation: one 'row X: column Y is Z; ...' line per body row."""
    n_head = header_row_count(table)
    keep = range(n_head, len(table)) if rows is None else sorted(r for r in set(rows) if r >= n_head)
    return "\n".join(row_to_text(table, i) for i in keep)


def build_context(item: Item, condition: str, retrieved: Retrieved | None = None, table_format: str = "markdown") -> str | None:
    """Context block for a condition; ``None`` if the condition is not applicable to the item."""
    if condition == "closed_book":
        return ""
    if condition == "full_context_rowwise":
        condition, table_format = "full_context", "rowwise"
    if condition == "full_context":
        rows, sents = None, list(range(len(item.text_sentences)))
    elif condition == "retrieved":
        if retrieved is None:
            raise ValueError("retrieved condition needs a Retrieved object")
        rows, sents = retrieved.table_rows, retrieved.sentences
    elif condition == "oracle":
        rows = item.gold_evidence.get("table_rows", [])
        sents = item.gold_evidence.get("sentences", [])
        if not rows and not sents:
            return None
    else:
        raise ValueError(f"unknown condition {condition!r}")
    parts = []
    if rows is None or rows:
        fmt = table_rowwise if table_format == "rowwise" else table_markdown
        parts.append("Table:\n" + fmt(item.table, rows))
    if sents:
        parts.append("Text:\n" + "\n".join(item.text_sentences[i] for i in sents))
    return "\n\n".join(parts)


def build_prompt(item: Item, condition: str, retrieved: Retrieved | None = None, version: str = PROMPT_VERSION) -> str | None:
    """Full prompt for ``item`` under ``condition`` (``None`` if not applicable)."""
    if condition == "closed_book":
        return load_template("closed_book", version).replace("{question}", item.question)
    ctx = build_context(item, condition, retrieved)
    if ctx is None:
        return None
    return load_template("context", version).replace("{context}", ctx).replace("{question}", item.question)


def build_mcq_prompt(item: Item, options: list[str], version: str = PROMPT_VERSION) -> str:
    ctx = build_context(item, "full_context") or ""
    opts = "\n".join(f"{letter}. {text}" for letter, text in zip("ABCD", options, strict=True))
    tpl = load_template("mcq", version)
    return tpl.replace("{context}", ctx).replace("{question}", item.question).replace("{options}", opts)
