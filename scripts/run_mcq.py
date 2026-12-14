#!/usr/bin/env python
"""Experiment 2: positional bias on 4-option multiple choice, all 4 cyclic rotations."""

from __future__ import annotations

import argparse
from pathlib import Path

from _common import select_models
from finqa_eval.backends import make_backend
from finqa_eval.data import load_subset
from finqa_eval.mcq import positional_metrics
from finqa_eval.runner import load_yaml, run_mcq


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/main.yaml")
    ap.add_argument("--limit", type=int, help="first N MCQ items (smoke runs)")
    ap.add_argument("--models", nargs="+", help="names from the models file (default: all)")
    ap.add_argument("--run-name", help="override run_name")
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    if args.run_name:
        cfg["run_name"] = args.run_name
    models_cfg = load_yaml(cfg["models_file"])
    items = load_subset("finqa", cfg["mcq"]["split_file"], cfg["data_dir"])
    if args.limit:
        items = items[: args.limit]
    out_dir = Path(cfg["predictions_dir"]) / cfg["run_name"]
    for spec in select_models(models_cfg, args.models):
        rows = run_mcq(make_backend(spec, models_cfg.get("defaults")), spec["name"], items, cfg, out_dir)
        m = positional_metrics(rows, n_boot=200)
        by_pos = " ".join(f"{k}={v['acc']:.3f}" for k, v in m["acc_by_gold_position"].items())
        print(f"{spec['name']:>16} items={m['n_items']} perm_avg_acc={m['permutation_avg_acc']['acc']:.3f} "
              f"acc_by_gold_pos[{by_pos}] consistency={m['consistency']['rate']:.3f} "
              f"extraction_fail={m['extraction_failure_rate']:.3f} picks={m['pick_counts']}")  # fmt: skip


if __name__ == "__main__":
    main()
