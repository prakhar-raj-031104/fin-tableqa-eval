"""Shared helpers for the CLI scripts."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def select_models(models_cfg: dict, names: list[str] | None) -> list[dict]:
    """Model specs from models.yaml, optionally filtered by ``name`` (or raw model id)."""
    specs = models_cfg["models"]
    if not names:
        return specs
    chosen = [s for s in specs if s["name"] in names or s["model"] in names]
    missing = set(names) - {s["name"] for s in chosen} - {s["model"] for s in chosen}
    if missing:
        raise SystemExit(f"models not found in models file: {sorted(missing)}")
    return chosen
