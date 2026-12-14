"""Evidence retrieval over table rows and text sentences, plus recall@k."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Protocol

from .data import Item, header_row_count

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower().replace(",", ""))


def column_names(table: list[list[str]]) -> list[str]:
    """One name per column, joining multi-row headers."""
    n_head = header_row_count(table)
    width = max((len(r) for r in table), default=0)
    names = []
    for c in range(width):
        parts = [table[r][c].strip() for r in range(n_head) if c < len(table[r]) and table[r][c].strip()]
        names.append(" ".join(parts))
    return names


def row_to_text(table: list[list[str]], idx: int) -> str:
    """Linearise one table row as 'row X: column Y is Z; ...' (used for retrieval and row-wise prompts)."""
    names = column_names(table)
    row = table[idx]
    label = row[0].strip() if row and row[0].strip() else f"{idx}"
    cells = []
    for c in range(1, len(row)):
        if not row[c].strip():
            continue
        col = names[c] if c < len(names) and names[c] else f"column {c}"
        cells.append(f"{col} is {row[c].strip()}")
    return f"row {label}: " + "; ".join(cells)


@dataclass
class Retrieved:
    table_rows: list[int]  # body-row indices, in table order (headers are added at prompt time)
    sentences: list[int]


class Retriever(Protocol):
    name: str

    def retrieve(self, item: Item, k_rows: int, k_sents: int) -> Retrieved: ...


def _top_k(scores: list[float], k: int) -> list[int]:
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    return sorted(order[:k])


class BM25Retriever:
    """BM25 (rank_bm25.BM25Okapi) fitted per document, separately for rows and sentences."""

    name = "bm25"

    def retrieve(self, item: Item, k_rows: int = 3, k_sents: int = 3) -> Retrieved:
        from rank_bm25 import BM25Okapi

        q = tokenize(item.question)
        n_head = header_row_count(item.table)
        body = list(range(n_head, len(item.table)))
        rows: list[int] = []
        if body and k_rows > 0:
            bm = BM25Okapi([tokenize(row_to_text(item.table, i)) or ["_"] for i in body])
            rows = [body[j] for j in _top_k(list(bm.get_scores(q)), k_rows)]
        sents: list[int] = []
        if item.text_sentences and k_sents > 0:
            bm = BM25Okapi([tokenize(s) or ["_"] for s in item.text_sentences])
            sents = _top_k(list(bm.get_scores(q)), k_sents)
        return Retrieved(rows, sents)


class DenseRetriever:
    """Optional sentence-transformers retriever (cosine similarity)."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        from sentence_transformers import SentenceTransformer  # optional dependency

        self.name = f"dense:{model_name}"
        self._model = SentenceTransformer(model_name)

    def _rank(self, query: str, docs: list[str], k: int) -> list[int]:
        if not docs or k <= 0:
            return []
        emb = self._model.encode([query, *docs], normalize_embeddings=True)
        return _top_k([float(x) for x in emb[1:] @ emb[0]], k)

    def retrieve(self, item: Item, k_rows: int = 3, k_sents: int = 3) -> Retrieved:
        n_head = header_row_count(item.table)
        body = list(range(n_head, len(item.table)))
        rows = [body[j] for j in self._rank(item.question, [row_to_text(item.table, i) for i in body], k_rows)]
        return Retrieved(rows, self._rank(item.question, item.text_sentences, k_sents))


def make_retriever(kind: str = "bm25", dense_model: str | None = None) -> Retriever:
    if kind == "bm25":
        return BM25Retriever()
    if kind == "dense":
        return DenseRetriever(dense_model) if dense_model else DenseRetriever()
    raise ValueError(f"unknown retriever {kind!r}")


def recall_at_k(item: Item, got: Retrieved) -> dict[str, float | bool | None]:
    """Recall of gold evidence. Gold header rows are ignored (headers are always shown).

    Returns ``None`` recalls when the item has no gold evidence of that kind.
    """
    n_head = header_row_count(item.table)
    gold_rows = {r for r in item.gold_evidence.get("table_rows", []) if r >= n_head}
    gold_sents = set(item.gold_evidence.get("sentences", []))
    hit_r = len(gold_rows & set(got.table_rows))
    hit_s = len(gold_sents & set(got.sentences))
    total = len(gold_rows) + len(gold_sents)
    return {
        "row_recall": hit_r / len(gold_rows) if gold_rows else None,
        "sent_recall": hit_s / len(gold_sents) if gold_sents else None,
        "recall": (hit_r + hit_s) / total if total else None,
        "all_gold_retrieved": (hit_r + hit_s == total) if total else None,
    }
