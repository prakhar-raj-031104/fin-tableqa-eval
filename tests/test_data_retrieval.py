import json

from finqa_eval.data import (
    Item,
    finqa_program_operands,
    header_row_count,
    load_finqa,
    load_tatqa,
    numbers_in,
    sample_ids,
)
from finqa_eval.prompts import build_context, build_prompt, table_markdown, table_rowwise
from finqa_eval.retrieval import BM25Retriever, Retrieved, recall_at_k, row_to_text

TABLE = [
    ["", "2019", "2018"],
    ["net revenue", "$ 5,829", "$ 5,735"],
    ["operating expenses", "1,200", "1,100"],
    ["interest income", "45", "40"],
    ["employee headcount", "900", "870"],
    ["dividends paid", "300", "280"],
]
TEXT = [
    "the company opened three new offices during the year .",
    "net revenue increased primarily due to higher retail electric prices .",
    "weather was milder than usual in the fourth quarter .",
    "the board approved a share repurchase programme .",
]


def toy_item(**kw) -> Item:
    base = dict(id="toy-1", dataset="finqa", question="what was the change in net revenue from 2018 to 2019?", table=TABLE,
                text_sentences=TEXT, gold_answer=94.0, answer_type="arithmetic", scale="",
                gold_evidence={"table_rows": [1], "sentences": [1]}, meta={})  # fmt: skip
    return Item(**(base | kw))


FINQA_RAW = [{
    "id": "ABC/2015/page_1.pdf-1", "pre_text": ["pre a .", "pre b ."], "post_text": ["post c ."],
    "table": [["", "2015"], ["revenue", "$ 100"], ["cost", "60"]],
    "qa": {"question": "what percentage of revenue is cost?", "answer": "60%", "exe_ans": 0.6, "program": "divide(60, 100)",
           "gold_inds": {"table_1": "...", "table_2": "...", "text_2": "post c ."}},
}, {
    "id": "ABC/2015/page_1.pdf-2", "pre_text": ["x ."], "post_text": [], "table": [["", "2015"], ["revenue", "$ 100"]],
    "qa": {"question": "did revenue exceed 50?", "answer": "yes", "exe_ans": "yes", "program": "greater(100, 50)", "gold_inds": {"table_1": "..."}},
}]  # fmt: skip
TATQA_RAW = [{
    "table": {"uid": "t", "table": [["", "2019", "2018"], ["Fixed Price", "$ 1,452.4", "$ 1,146.2"], ["Other", "44.1", "56.7"]]},
    "paragraphs": [{"uid": "p2", "order": 2, "text": "second"}, {"uid": "p1", "order": 1, "text": "first"}],
    "questions": [
        {"uid": "q1", "question": "change in Other?", "answer": -12.6, "derivation": "44.1-56.7", "answer_type": "arithmetic",
         "answer_from": "table-text", "rel_paragraphs": ["2"], "scale": "million"},
        {"uid": "q2", "question": "what is second?", "answer": ["second"], "derivation": "", "answer_type": "span",
         "answer_from": "text", "rel_paragraphs": ["2"], "scale": ""},
        {"uid": "q3", "question": "list", "answer": ["a", "b"], "derivation": "", "answer_type": "multi-span",
         "answer_from": "text", "rel_paragraphs": [], "scale": ""},
    ],
}]  # fmt: skip


def test_load_finqa(tmp_path):
    p = tmp_path / "f.json"
    p.write_text(json.dumps(FINQA_RAW))
    a, b = load_finqa(p)
    assert a.gold_answer == 0.6 and a.answer_type == "arithmetic" and a.meta["percent_gold"] == "decimal"
    assert a.text_sentences == ["pre a .", "pre b .", "post c ."]
    assert a.gold_evidence == {"table_rows": [1, 2], "sentences": [2]}
    assert a.meta["operands"] == [60.0, 100.0]
    assert b.gold_answer == "yes" and b.answer_type == "yes_no" and b.meta["percent_gold"] is None


def test_load_tatqa(tmp_path):
    p = tmp_path / "t.json"
    p.write_text(json.dumps(TATQA_RAW))
    items = load_tatqa(p)
    assert [it.id for it in items] == ["q1", "q2"]  # multi-span dropped
    q1, q2 = items
    assert q1.text_sentences == ["first", "second"]  # sorted by order
    assert q1.gold_answer == -12.6 and q1.scale == "million"
    assert q1.gold_evidence == {"table_rows": [2], "sentences": [1]}
    assert q1.meta["operands"] == [44.1, 56.7]
    assert q2.gold_answer == "second" and q2.gold_evidence == {"table_rows": [], "sentences": [1]}


def test_helpers():
    assert numbers_in("(19,911-15,916)/15,916") == [19911.0, 15916.0, 15916.0]
    assert finqa_program_operands("subtract(153.7, 139.9), divide(#0, const_100)") == [153.7, 139.9]
    assert header_row_count(TABLE) == 1
    assert header_row_count([["", "", "Years ended"], ["", "2019", "2018"], ["Sales", "1", "2"], ["Cost", "3", "4"]]) == 2


def test_sample_ids_deterministic():
    items = [toy_item(id=f"id{i}") for i in range(50)]
    a = sample_ids(items, 10, seed=13)
    assert a == sample_ids(list(reversed(items)), 10, seed=13)
    assert len(set(a)) == 10 and a != sample_ids(items, 10, seed=14)
    assert len(sample_ids(items, 500, seed=13)) == 50


def test_bm25_recall_on_toy_table():
    item = toy_item()
    got = BM25Retriever().retrieve(item, k_rows=1, k_sents=1)
    assert got.table_rows == [1] and got.sentences == [1]
    rec = recall_at_k(item, got)
    assert rec["row_recall"] == 1.0 and rec["sent_recall"] == 1.0 and rec["recall"] == 1.0
    assert rec["all_gold_retrieved"] is True


def test_recall_partial_and_missing_gold():
    item = toy_item(gold_evidence={"table_rows": [1, 4], "sentences": [3]})
    rec = recall_at_k(item, Retrieved([1, 2], [0]))
    assert rec["row_recall"] == 0.5 and rec["sent_recall"] == 0.0
    assert rec["recall"] == 1 / 3 and rec["all_gold_retrieved"] is False
    none = recall_at_k(toy_item(gold_evidence={"table_rows": [], "sentences": []}), Retrieved([1], [0]))
    assert none["recall"] is None and none["all_gold_retrieved"] is None


def test_serialisation_formats():
    assert row_to_text(TABLE, 1) == "row net revenue: 2019 is $ 5,829; 2018 is $ 5,735"
    md = table_markdown(TABLE, rows=[3])
    assert md.splitlines() == ["|  | 2019 | 2018 |", "| --- | --- | --- |", "| interest income | 45 | 40 |"]
    assert table_rowwise(TABLE, rows=[3]) == "row interest income: 2019 is 45; 2018 is 40"
    assert len(table_rowwise(TABLE).splitlines()) == 5


def test_prompt_conditions():
    item = toy_item()
    closed = build_prompt(item, "closed_book")
    assert item.question in closed and "5,829" not in closed
    full = build_prompt(item, "full_context")
    assert all(s in full for s in TEXT) and "| dividends paid | 300 | 280 |" in full
    oracle = build_context(item, "oracle")
    assert "net revenue" in oracle and "dividends" not in oracle and TEXT[1] in oracle and TEXT[0] not in oracle
    assert build_prompt(toy_item(gold_evidence={"table_rows": [], "sentences": []}), "oracle") is None
    rowwise = build_prompt(item, "full_context_rowwise")
    assert "row net revenue: 2019 is $ 5,829" in rowwise and "| --- |" not in rowwise
    retrieved = build_context(item, "retrieved", Retrieved([2], [0]))
    assert "operating expenses" in retrieved and "net revenue increased" not in retrieved
    assert full.rstrip().endswith(item.question) and "Answer: <value>" in full
