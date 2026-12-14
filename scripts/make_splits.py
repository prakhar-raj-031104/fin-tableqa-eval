#!/usr/bin/env python
"""Create the fixed-seed id subsets in data/splits/ (committed, so runs are reproducible)."""

from __future__ import annotations

import argparse

import _common  # noqa: F401
from finqa_eval.data import load_dataset, sample_ids, save_split
from finqa_eval.runner import load_yaml


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/main.yaml")
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    seed = int(cfg["seed"])
    for name, spec in cfg["datasets"].items():
        items = load_dataset(name, cfg["data_dir"])
        ids = sample_ids(items, int(spec["n"]), seed)
        save_split(spec["split_file"], name, ids, seed, f"{len(items)} eligible items")
        print(f"{name}: {len(ids)} of {len(items)} -> {spec['split_file']}")
    # MCQ subset: numeric FinQA items drawn from the main FinQA subset (so both experiments overlap).
    chosen = set(sample_ids(load_dataset("finqa", cfg["data_dir"]), int(cfg["datasets"]["finqa"]["n"]), seed))
    numeric = [it for it in load_dataset("finqa", cfg["data_dir"]) if it.id in chosen and it.answer_type == "arithmetic"]
    mseed = int(cfg["mcq"]["seed"])
    ids = sample_ids(numeric, int(cfg["mcq"]["n"]), mseed)
    save_split(cfg["mcq"]["split_file"], "finqa", ids, mseed, f"{len(numeric)} numeric items of the main FinQA subset")
    print(f"mcq: {len(ids)} of {len(numeric)} -> {cfg['mcq']['split_file']}")


if __name__ == "__main__":
    main()
