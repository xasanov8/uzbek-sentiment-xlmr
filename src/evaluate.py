"""
Baholash: confusion matrix, hisobot, xato tahlili va baseline bilan solishtiruv.

    python -m src.evaluate --checkpoint reports/xlm-roberta-base/best
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import classification_report, confusion_matrix  # noqa: E402

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.checkpoint import load_checkpoint  # noqa: E402
from src.data import build_loaders  # noqa: E402
from src.engine import evaluate as run_eval  # noqa: E402
from src.labels import LABELS  # noqa: E402


def plot_confusion(cm: np.ndarray, out: Path, title: str) -> None:
    normed = cm.astype(float) / np.clip(cm.sum(axis=1, keepdims=True), 1, None)
    fig, ax = plt.subplots(figsize=(5.6, 4.8), dpi=150)
    im = ax.imshow(normed, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(LABELS)), LABELS, rotation=20, ha="right")
    ax.set_yticks(range(len(LABELS)), LABELS)
    ax.set_xlabel("Bashorat")
    ax.set_ylabel("Haqiqiy")
    ax.set_title(title)
    for i in range(len(LABELS)):
        for j in range(len(LABELS)):
            ax.text(j, i, f"{normed[i, j]:.2f}\n({cm[i, j]})", ha="center",
                    va="center", fontsize=9,
                    color="white" if normed[i, j] > 0.55 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_history(history: dict, out: Path) -> None:
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4), dpi=150)
    ax1.plot(epochs, history["train_loss"], marker="o", label="train")
    ax1.plot(epochs, history["val_loss"], marker="o", label="val")
    ax1.set_xlabel("epoxa"); ax1.set_ylabel("loss"); ax1.set_title("Loss")
    ax1.legend(); ax1.grid(alpha=0.3)
    ax2.plot(epochs, history["val_acc"], marker="o", label="val accuracy")
    ax2.plot(epochs, history["val_f1"], marker="s", label="val macro-F1")
    ax2.set_xlabel("epoxa"); ax2.set_title("Validation metrikalari")
    ax2.legend(); ax2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Sentiment modelini baholash")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--errors", type=int, default=25)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto",
                        help="Kam xotirali mashinada cpu ishonchliroq")
    args = parser.parse_args()

    out_dir = args.out or args.checkpoint.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"Qurilma: {device}")
    model, tokenizer, remapper = load_checkpoint(args.checkpoint, device)

    _, _, test_loader = build_loaders(
        args.data_dir, tokenizer, args.batch_size, args.max_length,
        remapper=remapper,
    )
    stats, preds, targets, probs = run_eval(
        model, test_loader, device, len(LABELS), use_amp=device.type == "cuda"
    )
    print(f"TEST accuracy={stats.accuracy:.4f} macroF1={stats.macro_f1:.4f}")

    cm = confusion_matrix(targets.numpy(), preds.numpy(), labels=range(len(LABELS)))
    plot_confusion(cm, out_dir / "confusion_matrix.png", "XLM-RoBERTa — test")

    report_txt = classification_report(targets.numpy(), preds.numpy(),
                                       target_names=LABELS, digits=4, zero_division=0)
    print("\n" + report_txt)
    out_dir.joinpath("report.txt").write_text(report_txt, encoding="utf-8")
    out_dir.joinpath("report.json").write_text(
        json.dumps(classification_report(targets.numpy(), preds.numpy(),
                                         target_names=LABELS, output_dict=True,
                                         zero_division=0), indent=2),
        encoding="utf-8",
    )

    # Test metrikalarini o'qitish summary'siga qo'shamiz, shunda bitta
    # faylda ham o'qitish, ham test natijalari bo'ladi.
    summary_file = out_dir / "summary.json"
    if summary_file.exists():
        summary = json.loads(summary_file.read_text(encoding="utf-8"))
        per_class = {}
        for idx, name in enumerate(LABELS):
            mask = targets == idx
            per_class[name] = (
                round((preds[mask] == idx).float().mean().item(), 4)
                if mask.any() else None
            )
        summary["test_acc"] = round(stats.accuracy, 4)
        summary["test_macro_f1"] = round(stats.macro_f1, 4)
        summary["test_loss"] = round(stats.loss, 4)
        summary["per_class_recall"] = per_class
        summary_file.write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    history_file = out_dir / "history.json"
    if history_file.exists():
        plot_history(json.loads(history_file.read_text(encoding="utf-8")),
                     out_dir / "history.png")

    # --- Xato tahlili: model eng ishonch bilan adashgan sharhlar ---
    rows = test_loader.dataset.rows
    wrong = (preds != targets).nonzero(as_tuple=True)[0]
    confidences = probs[wrong].max(dim=1).values
    order = confidences.argsort(descending=True)
    errors = []
    for idx in wrong[order][: args.errors].tolist():
        errors.append({
            "text": rows[idx]["text"],
            "rating": rows[idx].get("rating"),
            "true": LABELS[targets[idx].item()],
            "pred": LABELS[preds[idx].item()],
            "confidence": round(probs[idx].max().item(), 4),
        })
    out_dir.joinpath("errors.json").write_text(
        json.dumps(errors, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(f"\nEng ishonchli xatolar ({len(wrong)} / {len(targets)} jami):")
    for row in errors[:10]:
        print(f"  [{row['true']} -> {row['pred']} {row['confidence']:.2f}] "
              f"(reyting: {row['rating']}) {row['text'][:80]}")

    # --- Baseline bilan solishtiruv ---
    baseline_file = Path("reports/baseline/summary.json")
    if baseline_file.exists():
        baseline = json.loads(baseline_file.read_text(encoding="utf-8"))
        md = (
            "| Model | Test accuracy | Test macro-F1 | O'qitish vaqti |\n"
            "|---|---|---|---|\n"
            f"| TF-IDF + LogReg (baseline) | {baseline['test_acc']:.4f} | "
            f"{baseline['test_macro_f1']:.4f} | {baseline['train_seconds']:.0f} s (CPU) |\n"
            f"| **XLM-RoBERTa fine-tuned** | **{stats.accuracy:.4f}** | "
            f"**{stats.macro_f1:.4f}** | see summary.json |\n"
        )
        gain = stats.macro_f1 - baseline["test_macro_f1"]
        md += f"\nMacro-F1 o'sishi: **+{gain:.4f}** ({gain / baseline['test_macro_f1'] * 100:.1f}%)\n"
        out_dir.joinpath("comparison.md").write_text(md, encoding="utf-8")
        print("\n" + md)

        fig, ax = plt.subplots(figsize=(6, 4.2), dpi=150)
        names = ["TF-IDF\n+ LogReg", "XLM-RoBERTa\nfine-tuned"]
        accs = [baseline["test_acc"], stats.accuracy]
        f1s = [baseline["test_macro_f1"], stats.macro_f1]
        x = np.arange(len(names))
        ax.bar(x - 0.18, accs, 0.36, label="accuracy", color="#94a3b8")
        ax.bar(x + 0.18, f1s, 0.36, label="macro-F1", color="#2563eb")
        for i, (a, f) in enumerate(zip(accs, f1s)):
            ax.text(i - 0.18, a + 0.015, f"{a:.3f}", ha="center", fontsize=9)
            ax.text(i + 0.18, f + 0.015, f"{f:.3f}", ha="center", fontsize=9)
        ax.set_xticks(x, names)
        ax.set_ylim(0, 1.0)
        ax.set_title("Baseline vs Transformer")
        ax.legend()
        ax.grid(alpha=0.3, axis="y")
        fig.tight_layout()
        fig.savefig(out_dir / "comparison.png")
        plt.close(fig)

    print(f"\nHisobotlar -> {out_dir}")


if __name__ == "__main__":
    main()
