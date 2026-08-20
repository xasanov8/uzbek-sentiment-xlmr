"""Yorliqlar va JSONL o'qish — torch'siz.

Bu modul ataylab hech qanday og'ir kutubxonaga bog'liq emas: TF-IDF
baseline'i ham, FastAPI xizmati ham buni PyTorch o'rnatmasdan ishlatishi
mumkin bo'lishi kerak.
"""
from __future__ import annotations

import json
from pathlib import Path

LABELS = ["negative", "neutral", "positive"]
LABEL_TO_ID = {name: i for i, name in enumerate(LABELS)}
ID_TO_LABEL = {i: name for i, name in enumerate(LABELS)}


def read_jsonl(path: str | Path) -> list[dict]:
    rows: list[dict] = []
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows
