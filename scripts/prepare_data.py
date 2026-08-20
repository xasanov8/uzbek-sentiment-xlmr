"""
Ma'lumot tayyorlash: xom sharhlardan 3 sinfli sentiment dataseti.

Manba: risqaliyevds/uzbek-sentiment-analysis (HuggingFace) — o'zbek
e-commerce platformalaridagi ~352 000 ta real mahsulot sharhi, har biriga
yulduz reytingidan olingan yorliq biriktirilgan.

Bu yerda hal qilinadigan uchta muammo:

1. YORLIQ ANIQ EMAS. Manbada 5 ta daraja bor: very poor / poor / fair /
   good / excellent. Bizga sentiment kerak, shuning uchun ularni 3 ga
   yig'amiz. "fair" -> neytral: bu eng bahsli qaror, chunki o'rta reyting
   ko'pincha "yomon emas, lekin..." degani. README'da shu izohlangan.

2. SINFLAR JUDA NOTEKIS. excellent 252k, fair 15.8k — nisbat 16:1.
   Shunday holda o'qitilgan model hamma narsani "ijobiy" deb ataydi va
   72% accuracy oladi — bu foydasiz model. Yechim: balanslangan namuna.

3. MATN IFLOS. Bir so'zli ("zor"), takrorlangan, emoji-only sharhlar bor.
   Juda qisqa va juda uzunlari filtrlanadi, dublikatlar tashlanadi.

    python scripts/prepare_data.py --per-class 8000
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import pandas as pd

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

PARQUET_URL = (
    "https://huggingface.co/api/datasets/risqaliyevds/"
    "uzbek-sentiment-analysis/parquet/default/train/0.parquet"
)

# 5 daraja -> 3 sinf.
RATING_TO_LABEL = {
    "very poor": "negative",
    "poor": "negative",
    "fair": "neutral",
    "good": "positive",
    "excellent": "positive",
}
LABELS = ["negative", "neutral", "positive"]

MIN_CHARS = 4
MAX_CHARS = 400


def normalize(text: str) -> str:
    """Yengil normalizatsiya.

    Ataylab minimal: XLM-R subword tokenizatori o'zi ko'p narsani hal qiladi,
    agressiv tozalash (masalan barcha tinish belgilarini olib tashlash)
    faqat foydali signalni yo'qotadi. Undov belgisi sentiment tashiydi.
    """
    text = unicodedata.normalize("NFKC", str(text))
    text = text.replace("’", "'").replace("ʻ", "'").replace("`", "'")
    text = re.sub(r"https?://\S+", " ", text)      # havolalar signal emas
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Sentiment datasetini tayyorlash")
    parser.add_argument("--per-class", type=int, default=8000,
                        help="Har bir sinfdan nechta namuna (balanslash uchun)")
    parser.add_argument("--out", type=Path, default=Path("data"))
    parser.add_argument("--val", type=float, default=0.1)
    parser.add_argument("--test", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cache", type=Path, default=Path("data/raw_reviews.parquet"))
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)

    if args.cache.exists():
        print(f"Keshdan o'qilmoqda: {args.cache}")
        df = pd.read_parquet(args.cache)
    else:
        print(f"Yuklanmoqda: {PARQUET_URL}")
        df = pd.read_parquet(PARQUET_URL)
        args.cache.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(args.cache)

    print(f"Xom qatorlar: {len(df):,}")
    print("Reyting taqsimoti:", dict(Counter(df["rating"])))

    df = df.rename(columns={"normalized_review_text": "text"})
    df["label"] = df["rating"].map(RATING_TO_LABEL)
    df = df[df["label"].notna()].copy()

    # --- Tozalash ---
    before = len(df)
    df["text"] = df["text"].map(normalize)
    df = df[df["text"].str.len().between(MIN_CHARS, MAX_CHARS)]
    print(f"Uzunlik filtri: {before:,} -> {len(df):,}")

    before = len(df)
    # Dublikatlarni matn bo'yicha tashlaymiz. "zo'r" ming marta takrorlanadi;
    # ular train va test'ga bo'linib ketsa, accuracy sun'iy ko'tariladi
    # (data leakage). Bu shu datasetdagi eng jiddiy tuzoq.
    df = df.drop_duplicates(subset="text")
    print(f"Dublikatlar: {before:,} -> {len(df):,}")

    print("3 sinfli taqsimot (balanslashdan oldin):", dict(Counter(df["label"])))

    # --- Balanslash ---
    rng = random.Random(args.seed)
    parts = []
    for label in LABELS:
        subset = df[df["label"] == label]
        take = min(args.per_class, len(subset))
        parts.append(subset.sample(n=take, random_state=args.seed))
        if take < args.per_class:
            print(f"  ogohlantirish: '{label}' uchun faqat {take} ta namuna bor")
    balanced = pd.concat(parts).sample(frac=1.0, random_state=args.seed)
    print("Balanslangandan keyin:", dict(Counter(balanced["label"])))

    # --- Stratifikatsiyalangan split ---
    splits = {"train": [], "val": [], "test": []}
    for label in LABELS:
        rows = balanced[balanced["label"] == label].to_dict("records")
        rng.shuffle(rows)
        n = len(rows)
        n_test = round(n * args.test)
        n_val = round(n * args.val)
        splits["test"] += rows[:n_test]
        splits["val"] += rows[n_test : n_test + n_val]
        splits["train"] += rows[n_test + n_val :]

    for name, rows in splits.items():
        rng.shuffle(rows)
        path = args.out / f"{name}.jsonl"
        with path.open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(
                    json.dumps(
                        {"text": row["text"], "label": row["label"],
                         "rating": row["rating"]},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        print(f"{name:<6} {len(rows):>6} -> {path}")

    meta = {
        "labels": LABELS,
        "rating_to_label": RATING_TO_LABEL,
        "per_class": args.per_class,
        "seed": args.seed,
        "source": "risqaliyevds/uzbek-sentiment-analysis",
        "counts": {k: len(v) for k, v in splits.items()},
    }
    (args.out / "meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nMeta -> {args.out / 'meta.json'}")


if __name__ == "__main__":
    main()
