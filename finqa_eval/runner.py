"""Experiment loops with an on-disk response cache (resume-safe, never re-queries)."""

from __future__ import annotations

import hashlib
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any

import yaml

from .backends import Backend, Generation
from .data import Item
from .mcq import LETTERS, extract_letter, make_mcq, rotate
from .prompts import PROMPT_VERSION, build_mcq_prompt, build_prompt, template_hash
from .retrieval import Retriever, recall_at_k
from .scoring import score_answer
from .taxonomy import label_error


def safe_name(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s)


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


class ResponseCache:
    """One JSON file per call: ``<root>/<run>/<model>/<group>/<id>.json``.

    A cached response is reused only if the prompt hash and generation settings match,
    so editing a prompt or a setting can never silently mix old and new outputs.
    """

    def __init__(self, root: str | Path, run: str, model: str) -> None:
        self.dir = Path(root) / safe_name(run) / safe_name(model)

    def path(self, group: str, item_id: str) -> Path:
        return self.dir / safe_name(group) / f"{safe_name(item_id)}.json"

    def get(self, group: str, item_id: str, key: dict[str, Any]) -> dict[str, Any] | None:
        p = self.path(group, item_id)
        if not p.exists():
            return None
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return None  # interrupted write: re-query
        return data if data.get("key") == key else None

    def put(self, group: str, item_id: str, key: dict[str, Any], gen: Generation, prompt: str) -> dict[str, Any]:
        p = self.path(group, item_id)
        p.parent.mkdir(parents=True, exist_ok=True)
        data = {"id": item_id, "group": group, "key": key, "prompt": prompt, "created": time.time(), **asdict(gen)}
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        tmp.replace(p)
        return data


def _query(
    backend: Backend, cache: ResponseCache, group: str, item_id: str, prompt: str, gen_cfg: dict[str, Any]
) -> dict[str, Any]:
    key = {"prompt_sha": sha(prompt), **gen_cfg}
    hit = cache.get(group, item_id, key)
    if hit is not None:
        return hit
    gen = backend.generate(prompt, max_tokens=gen_cfg["max_tokens"], temperature=gen_cfg["temperature"], seed=gen_cfg["seed"])
    return cache.put(group, item_id, key, gen, prompt)


def _map(fn, jobs: list, workers: int, desc: str) -> list:
    from tqdm import tqdm

    if workers <= 1:
        return [fn(j) for j in tqdm(jobs, desc=desc)]
    with ThreadPoolExecutor(workers) as ex:
        return list(tqdm(ex.map(fn, jobs), total=len(jobs), desc=desc))


def write_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def score_record(item: Item, condition: str, model: str, resp: dict[str, Any], retrieval: dict | None, tol: float) -> dict:
    """Score one cached response and attach the error label."""
    pg = item.meta.get("percent_gold")
    sc = score_answer(resp["text"], item.gold_answer, item.answer_type, gold_scale=item.scale, percent_gold=pg, tol=tol)
    label = None
    if not sc["correct"]:
        label = label_error(
            answer_type=item.answer_type, gold=item.gold_answer, extraction_failed=sc["extraction_failed"],
            pred_value=sc["pred_value"], pred_is_percent=sc["pred_is_percent"], pred_scale_mult=sc["pred_scale_mult"],
            response=resp["text"], gold_scale=item.scale, percent_gold=pg, operands=item.meta.get("operands"),
            condition=condition, all_gold_retrieved=(retrieval or {}).get("all_gold_retrieved"), tol=tol,
        )  # fmt: skip
    return {
        "id": item.id, "dataset": item.dataset, "model": model, "condition": condition,
        "answer_type": item.answer_type, "question": item.question, "gold": item.gold_answer, "scale": item.scale,
        "response": resp["text"], **sc, "error_label": label, "retrieval": retrieval,
        "latency_s": resp.get("latency_s"), "prompt_tokens": resp.get("prompt_tokens"),
        "completion_tokens": resp.get("completion_tokens"), "finish_reason": resp.get("finish_reason"),
    }  # fmt: skip


def run_condition(
    backend: Backend,
    model: str,
    items: list[Item],
    condition: str,
    cfg: dict[str, Any],
    retriever: Retriever | None,
    out_dir: str | Path,
) -> list[dict[str, Any]]:
    """Run one model on one condition and write ``<out_dir>/eval__<model>__<condition>.jsonl``."""
    gen_cfg = {k: cfg["generation"][k] for k in ("max_tokens", "temperature", "seed")}
    version = cfg.get("prompt_version", PROMPT_VERSION)
    cache = ResponseCache(cfg.get("raw_dir", "results/raw"), cfg["run_name"], model)
    k_rows, k_sents = cfg["retrieval"]["k_rows"], cfg["retrieval"]["k_sentences"]
    tol = float(cfg.get("scoring", {}).get("rel_tol", 1e-2))

    def job(item: Item) -> dict[str, Any] | None:
        got, rec = None, None
        if condition == "retrieved":
            assert retriever is not None
            got = retriever.retrieve(item, k_rows, k_sents)
            rec = recall_at_k(item, got) | {"retriever": retriever.name, "k_rows": k_rows, "k_sentences": k_sents}
        prompt = build_prompt(item, condition, got, version)
        if prompt is None:
            return None  # e.g. oracle without gold evidence
        resp = _query(backend, cache, condition, item.id, prompt, gen_cfg)
        row = score_record(item, condition, model, resp, rec, tol)
        tpl = "closed_book" if condition == "closed_book" else "context"
        return row | {"prompt_version": version, "prompt_template_sha": template_hash(tpl, version), **gen_cfg}

    rows = [r for r in _map(job, items, int(cfg.get("workers", 1)), f"{model} {condition}") if r is not None]
    write_jsonl(Path(out_dir) / f"eval__{safe_name(model)}__{condition}.jsonl", rows)
    return rows


def run_mcq(backend: Backend, model: str, items: list[Item], cfg: dict[str, Any], out_dir: str | Path) -> list[dict]:
    """Run the 4 cyclic rotations of every MCQ item; write ``mcq__<model>.jsonl``."""
    gen_cfg = {k: cfg["generation"][k] for k in ("max_tokens", "temperature", "seed")}
    version = cfg.get("prompt_version", PROMPT_VERSION)
    cache = ResponseCache(cfg.get("raw_dir", "results/raw"), cfg["run_name"], model)
    mcq_seed = int(cfg["mcq"]["seed"])
    jobs = [(item, make_mcq(item, mcq_seed), r) for item in items for r in range(4)]

    def job(args: tuple) -> dict[str, Any]:
        item, mcq, r = args
        arrangement = rotate(mcq.base, r)
        prompt = build_mcq_prompt(item, [mcq.options[i] for i in arrangement], version)
        resp = _query(backend, cache, f"mcq_rot{r}", item.id, prompt, gen_cfg)
        letter = extract_letter(resp["text"])
        picked = arrangement[LETTERS.index(letter)] if letter else None
        return {
            "id": item.id, "dataset": item.dataset, "model": model, "rotation": r, "gold_letter": LETTERS[r],
            "options_shown": [mcq.options[i] for i in arrangement], "option_kinds": [mcq.kinds[i] for i in arrangement],
            "picked_letter": letter, "picked_option": picked, "picked_kind": mcq.kinds[picked] if picked is not None else None,
            "correct": picked == 0, "response": resp["text"], "latency_s": resp.get("latency_s"),
            "prompt_tokens": resp.get("prompt_tokens"), "completion_tokens": resp.get("completion_tokens"),
            "prompt_version": version, "prompt_template_sha": template_hash("mcq", version), **gen_cfg,
        }  # fmt: skip

    rows = _map(job, jobs, int(cfg.get("workers", 1)), f"{model} mcq")
    write_jsonl(Path(out_dir) / f"mcq__{safe_name(model)}.jsonl", rows)
    return rows
