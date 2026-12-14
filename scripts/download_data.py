#!/usr/bin/env python
"""Download FinQA test and TAT-QA dev from their official repositories into data/raw/ (gitignored)."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import requests

SOURCES = {
    "raw/finqa/test.json": "https://raw.githubusercontent.com/czyssrs/FinQA/main/dataset/test.json",
    "raw/tatqa/tatqa_dataset_dev.json": "https://raw.githubusercontent.com/NExTplusplus/TAT-QA/master/dataset_raw/tatqa_dataset_dev.json",
}
# SHA-256 of the files this project was developed against (downloaded 2026-12-14).
EXPECTED_SHA256: dict[str, str] = {
    "raw/finqa/test.json": "831dbfb2e785dbc227f895ce3f24046433467aec67b09db2bd6ac7692a8a30dc",
    "raw/tatqa/tatqa_dataset_dev.json": "8da095a819af6db3c14877c6df2d4d29960e41d1a63dd1fa853507bd2a616af5",
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--force", action="store_true", help="re-download existing files")
    args = ap.parse_args()
    for rel, url in SOURCES.items():
        dest = Path(args.data_dir) / rel
        if dest.exists() and not args.force:
            print(f"exists   {dest}")
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            r = requests.get(url, timeout=120)
            r.raise_for_status()
            dest.write_bytes(r.content)
            print(f"fetched  {dest} ({len(r.content):,} bytes)")
        digest = hashlib.sha256(dest.read_bytes()).hexdigest()
        if EXPECTED_SHA256.get(rel) and digest != EXPECTED_SHA256[rel]:
            print(f"WARNING  {dest}: sha256 {digest} differs from the version used for the reported results")


if __name__ == "__main__":
    main()
