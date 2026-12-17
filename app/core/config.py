from __future__ import annotations
import os
from pathlib import Path
import yaml

BASE_DIR = Path(__file__).resolve().parents[2]


def load_config(path: str | os.PathLike | None = None) -> dict:
    cfg_path = Path(path) if path else BASE_DIR / "config.yaml"
    with open(cfg_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_path(value: str | os.PathLike) -> Path:
    p = Path(value)
    if not p.is_absolute():
        p = BASE_DIR / p
    return p
