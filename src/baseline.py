"""
Klassik baseline: TF-IDF + Logistic Regression.

Nima uchun kerak: 278 million parametrli modelni fine-tune qilishdan oldin
sodda yechim qanchalik uzoqqa borishini bilish shart. Agar TF-IDF 0.80
bersa va XLM-R 0.82 bersa — transformer bu masalada arzimaydi.
Bu solishtiruvsiz "0.85 accuracy oldim" degan gap hech narsa anglatmaydi.

Belgilar: so'z n-grammalari (1-2) + belgi n-grammalari (3-5).
Belgi n-grammalari o'zbek tilida muhim: til agglyutinativ ("yoqmadi",
"yoqmadimi", "yoqmagan" — bir o'zak, uchta alohida so'z), shuning uchun
so'z darajasidagi belgilar o'zaklarni ko'ra olmaydi.

    python -m src.baseline
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.pipeline import Pipeline, make_union

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.labels import LABEL_TO_ID, LABELS, read_jsonl  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="TF-IDF baseline")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("reports/baseline"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    train = read_jsonl(args.data_dir / "train.jsonl")
    test = read_jsonl(args.data_dir / "test.jsonl")
    train_texts = [r["text"] for r in train]
    train_labels = [LABEL_TO_ID[r["label"]] for r in train]
    test_texts = [r["text"] for r in test]
    test_labels = [LABEL_TO_ID[r["label"]] for r in test]
    print(f"train={len(train)} test={len(test)}")

    features = make_union(
        TfidfVectorizer(analyzer="word", ngram_range=(1, 2),
                        min_df=2, sublinear_tf=True),
        TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                        min_df=3, sublinear_tf=True),
    )
    pipeline = Pipeline(
        [
            ("features", features),
            ("clf", LogisticRegression(max_iter=2000, C=4.0)),
        ]
    )

    started = time.perf_counter()
    pipeline.fit(train_texts, train_labels)
    fit_seconds = time.perf_counter() - started

    preds = pipeline.predict(test_texts)
    truth = test_labels

    acc = accuracy_score(truth, preds)
    macro_f1 = f1_score(truth, preds, average="macro")
    report = classification_report(truth, preds, target_names=LABELS, digits=4)

    print(f"\nTEST accuracy={acc:.4f} macroF1={macro_f1:.4f}")
    print(f"O'qitish vaqti: {fit_seconds:.1f} s (CPU)")
    print("\n" + report)

    n_features = pipeline.named_steps["features"].transform(train_texts[:1]).shape[1]
    summary = {
        "model": "tfidf+logreg",
        "test_acc": round(float(acc), 4),
        "test_macro_f1": round(float(macro_f1), 4),
        "train_seconds": round(fit_seconds, 1),
        "n_features": int(n_features),
        "device": "cpu",
    }
    args.out.joinpath("summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    args.out.joinpath("report.txt").write_text(report, encoding="utf-8")
    print(f"\nNatijalar -> {args.out}")


if __name__ == "__main__":
    main()
