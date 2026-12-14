#!/usr/bin/env python
"""Experiment 1: every model x item x context condition. Resumable via the response cache."""

from __future__ import annotations

import argparse
from pathlib import Path

from _common import select_models
from finqa_eval.backends import make_backend
from finqa_eval.data import load_subset
from finqa_eval.prompts import CONDITIONS
from finqa_eval.retrieval import make_retriever
from finqa_eval.runner import load_yaml, run_condition


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/main.yaml")
    ap.add_argument("--limit", type=int, help="first N items of each dataset subset (smoke runs)")
    ap.add_argument("--models", nargs="+", help="names from the models file (default: all)")
    ap.add_argument("--conditions", nargs="+", choices=CONDITIONS, help="default: those in the config")
    ap.add_argument("--datasets", nargs="+", help="default: those in the config")
    ap.add_argument("--run-name", help="override run_name (use a separate name for smoke runs)")
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    if args.run_name:
        cfg["run_name"] = args.run_name
    models_cfg = load_yaml(cfg["models_file"])
    conditions = args.conditions or cfg["conditions"]
    items = []
    for name, spec in cfg["datasets"].items():
        if args.datasets and name not in args.datasets:
            continue
        subset = load_subset(name, spec["split_file"], cfg["data_dir"])
        items += subset[: args.limit] if args.limit else subset
    retriever = None
    if "retrieved" in conditions:
        retriever = make_retriever(cfg["retrieval"]["retriever"], cfg["retrieval"].get("dense_model"))
    out_dir = Path(cfg["predictions_dir"]) / cfg["run_name"]
    for spec in select_models(models_cfg, args.models):
        backend = make_backend(spec, models_cfg.get("defaults"))
        for cond in conditions:
            rows = run_condition(backend, spec["name"], items, cond, cfg, retriever, out_dir)
            n = len(rows)
            acc = sum(r["correct"] for r in rows) / n if n else float("nan")
            fail = sum(r["extraction_failed"] for r in rows) / n if n else float("nan")
            print(f"{spec['name']:>16} {cond:<22} n={n:<4} acc={acc:.3f} extraction_fail={fail:.3f}")
    print(f"predictions written to {out_dir}; run scripts/make_report.py to build tables")


if __name__ == "__main__":
    main()
