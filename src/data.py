"""Dataset va tokenizatsiya."""
from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from src.labels import LABEL_TO_ID, LABELS, read_jsonl  # noqa: F401


class ReviewDataset(Dataset):
    """JSONL fayldan sharh va yorliq o'qiydi.

    Tokenizatsiya bu yerda emas, collate funksiyasida bajariladi —
    shunda padding batch bo'yicha dinamik bo'ladi (eng uzun namunaga qadar,
    har doim 128 gacha emas). Sharhlarning yarmi 30 belgidan qisqa, shuning
    uchun dinamik padding o'qitishni sezilarli tezlashtiradi.
    """

    def __init__(self, path: Path) -> None:
        self.rows: list[dict] = read_jsonl(path)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict:
        row = self.rows[index]
        return {"text": row["text"], "label": LABEL_TO_ID[row["label"]]}

    def texts(self) -> list[str]:
        return [r["text"] for r in self.rows]

    def labels(self) -> list[int]:
        return [LABEL_TO_ID[r["label"]] for r in self.rows]


class Collator:
    """Batchni tokenizatsiya qiladi va tensorlarga aylantiradi."""

    def __init__(self, tokenizer, max_length: int = 128, remapper=None) -> None:
        self.tokenizer = tokenizer
        self.max_length = max_length
        # Lug'at qisqartirilgan bo'lsa, tokenizator chiqargan eski id lar
        # kichik lug'at indekslariga o'tkaziladi (src/vocab.py ga qarang).
        self.remapper = remapper

    def __call__(self, batch: list[dict]) -> dict[str, torch.Tensor]:
        encoded = self.tokenizer(
            [item["text"] for item in batch],
            padding=True,           # batch ichidagi eng uzuniga qadar
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        if self.remapper is not None:
            encoded = self.remapper(encoded)
        encoded["labels"] = torch.tensor(
            [item["label"] for item in batch], dtype=torch.long
        )
        return encoded


def build_loaders(
    data_dir: Path,
    tokenizer,
    batch_size: int = 16,
    max_length: int = 128,
    num_workers: int = 0,
    remapper=None,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    collate = Collator(tokenizer, max_length, remapper)
    data_dir = Path(data_dir)
    common = dict(
        batch_size=batch_size, collate_fn=collate,
        num_workers=num_workers, pin_memory=True,
    )
    return (
        DataLoader(ReviewDataset(data_dir / "train.jsonl"), shuffle=True, **common),
        DataLoader(ReviewDataset(data_dir / "val.jsonl"), shuffle=False, **common),
        DataLoader(ReviewDataset(data_dir / "test.jsonl"), shuffle=False, **common),
    )
