"""
Tayyor model bilan bashorat qilish.

    python scripts/predict.py --text "juda yoqdi, rahmat"
    python scripts/predict.py --file sharhlar.txt
    echo "yomon mahsulot" | python scripts/predict.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.checkpoint import load_checkpoint  # noqa: E402
from src.labels import LABELS  # noqa: E402

EMOJI = {"negative": "🔴", "neutral": "🟡", "positive": "🟢"}


@torch.no_grad()
def predict(texts: list[str], checkpoint: Path, batch_size: int = 32,
            device: str = "auto") -> list[dict]:
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    model, tokenizer, remapper = load_checkpoint(checkpoint, device)

    results: list[dict] = []
    for start in range(0, len(texts), batch_size):
        chunk = texts[start : start + batch_size]
        encoded = tokenizer(chunk, padding=True, truncation=True,
                            max_length=128, return_tensors="pt")
        # Lug'at qisqartirilgan bo'lsa, id larni kichik lug'atga o'tkazamiz
        if remapper is not None:
            encoded = remapper(encoded)
        encoded = encoded.to(device)
        probs = torch.softmax(model(**encoded).logits.float(), dim=1).cpu()
        for text, row in zip(chunk, probs):
            idx = int(row.argmax())
            results.append({
                "text": text,
                "label": LABELS[idx],
                "confidence": round(float(row[idx]), 4),
                "scores": {name: round(float(v), 4) for name, v in zip(LABELS, row)},
            })
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Sentiment bashorati")
    parser.add_argument("--checkpoint", type=Path,
                        default=Path("reports/xlm-roberta-base/best"))
    parser.add_argument("--text", nargs="*", default=None)
    parser.add_argument("--file", type=Path, default=None)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()

    if args.text:
        texts = args.text
    elif args.file:
        texts = [ln.strip() for ln in args.file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    elif not sys.stdin.isatty():
        texts = [ln.strip() for ln in sys.stdin if ln.strip()]
    else:
        # Namuna sharhlar — modelni tez sinab ko'rish uchun
        texts = [
            "juda zo'r mahsulot, rahmat sotuvchiga",
            "pul isrof, umuman tavsiya qilmayman",
            "yomon emas, lekin narxiga arzimaydi",
            "yetkazib berish kechikdi, lekin mahsulot yaxshi",
            "sifati o'rtacha, kutganimdan pastroq",
        ]
        print("(matn berilmadi — namuna sharhlar ishlatilmoqda)\n")

    for row in predict(texts, args.checkpoint, device=args.device):
        mark = EMOJI.get(row["label"], "")
        scores = "  ".join(f"{k}={v:.3f}" for k, v in row["scores"].items())
        print(f"{mark} {row['label']:<9} ({row['confidence']:.3f})  {row['text']}")
        print(f"    {scores}")


if __name__ == "__main__":
    main()
