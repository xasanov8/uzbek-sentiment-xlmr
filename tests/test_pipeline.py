"""
Pipeline testlari.

    pytest -q
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.engine import build_lr_lambda, macro_f1_score  # noqa: E402
from src.labels import LABEL_TO_ID, LABELS, read_jsonl  # noqa: E402

DATA = ROOT / "data"
needs_data = pytest.mark.skipif(
    not (DATA / "train.jsonl").exists(),
    reason="data/train.jsonl yo'q — avval scripts/prepare_data.py ishlating",
)


# ---------- Metrikalar ----------

def test_macro_f1_perfect():
    preds = torch.tensor([0, 1, 2, 0, 1, 2])
    assert macro_f1_score(preds, preds.clone(), 3) == pytest.approx(1.0)


def test_macro_f1_punishes_ignored_class():
    """Macro-F1 nima uchun accuracy'dan afzalligini ko'rsatadigan test.

    Model neytral sinfni butunlay e'tiborsiz qoldiradi. Accuracy 2/3 = 0.67
    bo'lib qoladi, lekin macro-F1 keskin tushadi — chunki bir sinfning F1'i nol.
    """
    targets = torch.tensor([0] * 10 + [1] * 10 + [2] * 10)
    preds = torch.tensor([0] * 10 + [0] * 10 + [2] * 10)  # 1-sinf butunlay yo'q

    accuracy = (preds == targets).float().mean().item()
    f1 = macro_f1_score(preds, targets, 3)

    assert accuracy == pytest.approx(2 / 3)
    assert f1 < 0.6, f"macro-F1 e'tiborsiz qolgan sinfni jazolamadi: {f1}"


def test_macro_f1_handles_missing_class_without_crash():
    targets = torch.tensor([0, 0, 0])
    preds = torch.tensor([0, 0, 0])
    assert 0.0 <= macro_f1_score(preds, targets, 3) <= 1.0


# ---------- Learning rate jadvali ----------

def test_warmup_starts_near_zero_and_peaks_at_one():
    total_steps = 1000
    lr_lambda = build_lr_lambda(total_steps, warmup_ratio=0.1)
    warmup_steps = 100

    assert lr_lambda(0) == pytest.approx(0.0)
    assert lr_lambda(warmup_steps // 2) == pytest.approx(0.5)
    assert lr_lambda(warmup_steps) == pytest.approx(1.0)


def test_decay_reaches_zero_at_the_end():
    total_steps = 1000
    lr_lambda = build_lr_lambda(total_steps, warmup_ratio=0.1)

    assert lr_lambda(total_steps) == pytest.approx(0.0, abs=1e-6)
    # Oxirgi qadamdan keyin ham manfiy bo'lmasligi kerak
    assert lr_lambda(total_steps + 50) >= 0.0


def test_schedule_is_monotonic_after_warmup():
    lr_lambda = build_lr_lambda(1000, warmup_ratio=0.1)
    values = [lr_lambda(s) for s in range(100, 1000, 50)]
    assert all(a >= b for a, b in zip(values, values[1:]))


# ---------- Yorliqlar ----------

def test_label_mapping_is_consistent():
    assert LABELS == ["negative", "neutral", "positive"]
    assert all(LABEL_TO_ID[name] == i for i, name in enumerate(LABELS))


# ---------- Ma'lumot yaxlitligi ----------

@needs_data
def test_splits_have_no_text_overlap():
    """Eng jiddiy tuzoq: bir xil sharh matni ham train, ham test'da bo'lsa,
    test accuracy sun'iy ko'tariladi. prepare_data.py dublikatlarni
    tashlaydi — bu test shu qoida buzilmaganini kafolatlaydi."""
    train = {r["text"] for r in read_jsonl(DATA / "train.jsonl")}
    val = {r["text"] for r in read_jsonl(DATA / "val.jsonl")}
    test = {r["text"] for r in read_jsonl(DATA / "test.jsonl")}

    assert not train & test, f"{len(train & test)} ta sharh ikkala split'da"
    assert not train & val
    assert not val & test


@needs_data
def test_classes_are_balanced():
    from collections import Counter

    for name in ("train", "val", "test"):
        counts = Counter(r["label"] for r in read_jsonl(DATA / f"{name}.jsonl"))
        assert set(counts) == set(LABELS)
        # Balanslangandan keyin farq 1 dan oshmasligi kerak (yaxlitlash)
        assert max(counts.values()) - min(counts.values()) <= 1, counts


@needs_data
def test_rating_to_label_mapping_holds():
    """Har bir yorliq o'zining reytingiga mos kelishi kerak."""
    mapping = json.loads((DATA / "meta.json").read_text(encoding="utf-8"))["rating_to_label"]
    for row in read_jsonl(DATA / "test.jsonl"):
        assert mapping[row["rating"]] == row["label"]


@needs_data
def test_texts_are_not_empty():
    for name in ("train", "val", "test"):
        for row in read_jsonl(DATA / f"{name}.jsonl"):
            assert row["text"].strip(), "bo'sh matn topildi"
            assert len(row["text"]) <= 400
