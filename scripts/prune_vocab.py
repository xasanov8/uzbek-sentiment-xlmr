"""
Korpus asosida XLM-R lug'atini qisqartirish.

Lug'at **butun 352 000 ta sharhdan** quriladi, faqat o'qitish to'plamidan
emas — shunda test va kelajakdagi sharhlar uchun ham qamrov yuqori bo'ladi.

    python scripts/prune_vocab.py

Natija: data/vocab_map.json
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.labels import read_jsonl  # noqa: E402
from src.vocab import build_lookup, collect_used_ids, save_vocab_map  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Lug'atni qisqartirish")
    parser.add_argument("--model", default="xlm-roberta-base")
    parser.add_argument("--corpus", type=Path, default=Path("data/raw_reviews.parquet"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("data/vocab_map.json"))
    parser.add_argument("--min-count", type=int, default=1,
                        help="Token kamida shuncha marta uchrashi kerak")
    args = parser.parse_args()

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    old_vocab_size = len(tokenizer)

    if args.corpus.exists():
        texts = pd.read_parquet(args.corpus)["normalized_review_text"].astype(str).tolist()
        source = f"{args.corpus} ({len(texts):,} ta sharh)"
    else:
        # Zaxira: faqat tayyorlangan split'lardan
        texts = [r["text"] for name in ("train", "val", "test")
                 for r in read_jsonl(args.data_dir / f"{name}.jsonl")]
        source = f"jsonl split'lar ({len(texts):,} ta sharh)"

    print(f"Korpus: {source}")
    print(f"Tokenizatsiya qilinmoqda...")
    kept_ids, counts = collect_used_ids(texts, tokenizer, min_count=args.min_count)

    print(f"\nEski lug'at : {old_vocab_size:,} token")
    print(f"Yangi lug'at: {len(kept_ids):,} token "
          f"({len(kept_ids) / old_vocab_size * 100:.1f}%)")

    embed_dim = 768
    old_embed = old_vocab_size * embed_dim
    new_embed = len(kept_ids) * embed_dim
    print(f"Embedding   : {old_embed / 1e6:.0f}M -> {new_embed / 1e6:.0f}M parametr "
          f"({(old_embed - new_embed) / 1e6:.0f}M tejaldi, "
          f"{(old_embed - new_embed) * 4 / 2**20:.0f} MB fp32 da)")

    # --- Test to'plamida OOV darajasini o'lchash ---
    lookup = build_lookup(kept_ids, old_vocab_size)
    new_unk = kept_ids.index(3)
    test_rows = read_jsonl(args.data_dir / "test.jsonl")
    total = oov = 0
    for row in test_rows:
        ids = tokenizer(row["text"], add_special_tokens=True)["input_ids"]
        for tid in ids:
            total += 1
            if tid != 3 and lookup[tid].item() == new_unk:
                oov += 1
    oov_rate = oov / max(1, total)
    print(f"Test OOV    : {oov_rate * 100:.4f}% ({oov} / {total} token)")

    stats = {
        "base_model": args.model,
        "old_vocab_size": old_vocab_size,
        "new_vocab_size": len(kept_ids),
        "coverage_pct": round(len(kept_ids) / old_vocab_size * 100, 2),
        "corpus": source,
        "corpus_docs": len(texts),
        "unique_tokens_in_corpus": len(counts),
        "min_count": args.min_count,
        "test_oov_rate": round(oov_rate, 6),
        "embedding_params_before": old_embed,
        "embedding_params_after": new_embed,
    }
    save_vocab_map(args.out, kept_ids, stats)
    print(f"\n-> {args.out}")


if __name__ == "__main__":
    main()
