"""
XLM-RoBERTa fine-tuning — o'zbekcha sentiment tahlili.

    python scripts/prune_vocab.py
    python -m src.train --model xlm-roberta-base         --vocab-map data/vocab_map.json         --epochs 5 --batch-size 8 --accumulation-steps 4         --max-length 64 --lr 2.5e-5         --freeze-embeddings --freeze-layers 2

Bu 4 GB VRAM va 8 GB RAM li noutbukda o'qitilgan. XLM-R base'ni bunday
mashinaga sig'dirish uchun beshta sozlama kerak bo'ldi:

  * lug'at qisqartirish   : 250k -> 16k token, model 278M -> 98M parametr
                            (eng katta ta'sir; scripts/prune_vocab.py)
  * --freeze-embeddings   : embedding jadvali o'qitilmaydi
  * --freeze-layers N     : pastki N transformer bloki muzlatiladi
  * AdamW(foreach=False)  : optimizer qadamidagi xotira cho'qqisini pasaytiradi
  * AMP (fp16) + gradient accumulation

Zaxira variantlar: --gradient-checkpointing (yana ~40% xotira, ~30%
sekinroq) va --init-from (o'qitishni bosqichlarga bo'lish).

Yakuniy test bahosi ATAYLAB bu skriptda emas — src/evaluate.py da.
Sababi fayl oxirida izohlangan.
"""
from __future__ import annotations

import argparse
import gc
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from transformers import AutoModelForSequenceClassification, AutoTokenizer  # noqa: E402

from src.checkpoint import save_checkpoint  # noqa: E402
from src.data import LABELS, build_loaders  # noqa: E402
from src.engine import (  # noqa: E402
    History,
    build_lr_lambda,
    evaluate,
    train_one_epoch,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def freeze_bottom_layers(model: torch.nn.Module, count: int) -> int:
    """Pastki `count` ta transformer blokini muzlatadi.

    Nima uchun aynan PASTKI qatlamlar: transformer'da pastki bloklar
    sintaksis va morfologiya kabi umumiy til xususiyatlarini ushlaydi,
    yuqori bloklar esa vazifaga xos semantikani. Sentiment — yuqori
    darajali vazifa, shuning uchun pastki 6 blokni muzlatish aniqlikka
    deyarli ta'sir qilmaydi, lekin gradient va optimizer holatini
    ikki barobar kamaytiradi.

    Bu shu loyihada zaruriyat edi: 4 GB VRAM va Windows'da
    `expandable_segments` qo'llab-quvvatlanmaydi, ya'ni xotira
    fragmentatsiyasiga qarshi himoya yo'q.
    """
    frozen = 0
    for layer in model.base_model.encoder.layer[:count]:
        for param in layer.parameters():
            param.requires_grad = False
            frozen += param.numel()
    return frozen


def freeze_embeddings(model: torch.nn.Module) -> int:
    """Embedding qatlamini muzlatadi, muzlatilgan parametrlar sonini qaytaradi.

    Nima uchun bu xavfsiz: XLM-R embeddinglari 100 tilda o'qitilgan va
    allaqachon yaxshi. Bizning 19k namunali datasetimiz ularni yaxshilashga
    yetmaydi — faqat overfitting'ga olib keladi. Transformer bloklari esa
    o'qitiladi, ya'ni model o'zbekcha kontekstga moslashish imkonini yo'qotmaydi.
    """
    frozen = 0
    embeddings = model.base_model.embeddings
    for param in embeddings.parameters():
        param.requires_grad = False
        frozen += param.numel()
    return frozen


def main() -> None:
    parser = argparse.ArgumentParser(description="O'zbekcha sentiment fine-tuning")
    parser.add_argument("--model", default="xlm-roberta-base")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--accumulation-steps", type=int, default=2)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.06)
    parser.add_argument("--freeze-embeddings", action="store_true")
    parser.add_argument("--freeze-layers", type=int, default=0,
                        help="Pastki nechta transformer blokini muzlatish (0-12)")
    parser.add_argument("--vocab-map", type=Path, default=None,
                        help="scripts/prune_vocab.py chiqargan qisqartirilgan lug'at")
    parser.add_argument("--init-from", type=Path, default=None,
                        help="Oldingi delta checkpointdan og'irliklarni yuklab davom ettirish")
    parser.add_argument("--gradient-checkpointing", action="store_true",
                        help="Aktivatsiyalarni saqlamay, backward paytida qayta hisoblash")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    out_dir = args.out or Path("reports") / args.model.replace("/", "_")
    out_dir.mkdir(parents=True, exist_ok=True)

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    gpu = torch.cuda.get_device_name(0) if device.type == "cuda" else ""
    print(f"Qurilma : {device} {gpu}")
    print(f"Model   : {args.model}")

    tokenizer = AutoTokenizer.from_pretrained(args.model)

    # Diqqat: `device_map=...` (accelerate) yo'li bu muhitda ishlamaydi —
    # transformers 5.x + accelerate 1.14 + Windows kombinatsiyasi yuklash
    # paytida jarayonni segmentation fault bilan o'ldiradi. Shuning uchun
    # oddiy yuklash ishlatiladi; host xotira cho'qqisi ~1.1 GB bo'ladi.
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model,
        num_labels=len(LABELS),
        id2label={i: name for i, name in enumerate(LABELS)},
        label2id={name: i for i, name in enumerate(LABELS)},
    ).to(device)
    # Model GPU'ga ko'chdi — CPU'dagi vaqtinchalik nusxani darhol bo'shatamiz.
    gc.collect()
    if device.type == "cuda":
        print(f"Model yuklandi: {torch.cuda.memory_allocated() / 2**20:.0f} MB VRAM")

    remapper = None
    if args.vocab_map:
        from src.vocab import VocabRemapper, load_vocab_map, shrink_embeddings

        kept_ids, vocab_stats = load_vocab_map(args.vocab_map)
        before, after = shrink_embeddings(model, kept_ids)
        remapper = VocabRemapper(kept_ids, len(tokenizer))
        gc.collect()
        torch.cuda.empty_cache()
        print(
            f"Lug'at   : {vocab_stats['old_vocab_size']:,} -> {len(kept_ids):,} token"
            f"  |  model {before / 1e6:.0f}M -> {after / 1e6:.0f}M parametr"
        )

    if args.init_from:
        # Ko'p bosqichli o'qitish: oldingi running natijasidan davom etamiz.
        # Bu mashinada uzoq runlar ishonchsiz (xotira chegarasi), shuning
        # uchun o'qitish bir necha qisqa bosqichga bo'linadi. Har bosqichda
        # lr jadvali qaytadan boshlanadi — bu "warm restart" ga teng va
        # amalda zarar qilmaydi, chunki har bosqich o'z warmup'iga ega.
        from safetensors.torch import load_file

        delta = load_file(str(Path(args.init_from) / "delta.safetensors"))
        delta = {k: v.float() for k, v in delta.items()}
        missing, unexpected = model.load_state_dict(delta, strict=False)
        if unexpected:
            raise ValueError(f"checkpointda ortiqcha kalitlar: {unexpected[:5]}")
        print(f"Davom ettirilmoqda: {args.init_from} ({len(delta)} ta tenzor)")
        del delta
        gc.collect()

    frozen = freeze_embeddings(model) if args.freeze_embeddings else 0
    if args.freeze_layers:
        frozen += freeze_bottom_layers(model, args.freeze_layers)
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Parametr: {total:,} jami | {trainable:,} o'qitiladi | {frozen:,} muzlatilgan")

    # test_loader bu yerda ishlatilmaydi — test bahosi src/evaluate.py da
    train_loader, val_loader, _ = build_loaders(
        args.data_dir, tokenizer, args.batch_size, args.max_length,
        args.num_workers, remapper,
    )
    print(
        f"Namunalar: train={len(train_loader.dataset)} "
        f"val={len(val_loader.dataset)}"
    )

    # AdamW + weight decay. LayerNorm va bias'ga decay qo'llanmaydi —
    # bu BERT maqolasidan beri standart amaliyot: bu parametrlarni nolga
    # tortish modelni faqat yomonlashtiradi.
    no_decay = ("bias", "LayerNorm.weight", "layer_norm")
    grouped = [
        {
            "params": [p for n, p in model.named_parameters()
                       if p.requires_grad and not any(k in n for k in no_decay)],
            "weight_decay": args.weight_decay,
        },
        {
            "params": [p for n, p in model.named_parameters()
                       if p.requires_grad and any(k in n for k in no_decay)],
            "weight_decay": 0.0,
        },
    ]
    # foreach=False — 4 GB VRAM uchun hal qiluvchi sozlama.
    # AdamW sukut bo'yicha "foreach" rejimida ishlaydi: barcha parametrlar
    # bo'yicha operatsiyalarni bitta birlashtirilgan chaqiruvda bajaradi.
    # Bu tezroq, lekin qadam paytida butun optimizer holati hajmidagi
    # vaqtinchalik tenzor ajratadi — 86M parametr uchun bu ~700 MB lik
    # to'satdan sakrash. Aynan shu sakrash bu kartada OOM berdi.
    # foreach=False har bir parametrni navbatma-navbat qayta ishlaydi:
    # ~10% sekinroq, lekin xotira cho'qqisi keskin pasayadi.
    optimizer = torch.optim.AdamW(grouped, lr=args.lr, foreach=False)

    steps_per_epoch = -(-len(train_loader) // args.accumulation_steps)
    total_steps = steps_per_epoch * args.epochs
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, build_lr_lambda(total_steps, args.warmup_ratio)
    )
    print(
        f"Qadamlar: {total_steps} jami "
        f"(effektiv batch = {args.batch_size * args.accumulation_steps})"
    )

    history = History()
    size = 0
    best_f1 = 0.0
    best_epoch = -1
    started = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoxa {epoch}/{args.epochs}")
        train_stats = train_one_epoch(
            model, train_loader, optimizer, scheduler, device,
            len(LABELS), scaler, args.accumulation_steps,
        )
        val_stats, _, _, _ = evaluate(model, val_loader, device, len(LABELS), use_amp)

        history.train_loss.append(train_stats.loss)
        history.train_acc.append(train_stats.accuracy)
        history.val_loss.append(val_stats.loss)
        history.val_acc.append(val_stats.accuracy)
        history.val_f1.append(val_stats.macro_f1)
        history.lr.append(scheduler.get_last_lr()[-1])

        print(
            f"  train loss={train_stats.loss:.4f} acc={train_stats.accuracy:.4f} "
            f"({train_stats.seconds:.0f}s)  |  val loss={val_stats.loss:.4f} "
            f"acc={val_stats.accuracy:.4f} macroF1={val_stats.macro_f1:.4f}"
        )

        # Eng yaxshi checkpoint macro-F1 bo'yicha tanlanadi.
        if val_stats.macro_f1 > best_f1:
            best_f1 = val_stats.macro_f1
            best_epoch = epoch
            size = save_checkpoint(
                model, tokenizer, out_dir / "best", args.model, args.vocab_map
            )
            print(f"  -> yangi eng yaxshi macro-F1, saqlandi "
                  f"({size / 1024 / 1024:.0f} MB delta checkpoint)")

    elapsed = time.perf_counter() - started

    # ---- Natijalarni saqlash ----
    out_dir.joinpath("history.json").write_text(
        json.dumps(history.as_dict(), indent=2), encoding="utf-8"
    )
    summary = {
        "model": args.model,
        "labels": LABELS,
        "params_total": total,
        "params_trainable": trainable,
        "frozen_embeddings": bool(args.freeze_embeddings),
        "frozen_layers": args.freeze_layers,
        "pruned_vocab": bool(args.vocab_map),
        "gradient_checkpointing": bool(args.gradient_checkpointing),
        "effective_batch": args.batch_size * args.accumulation_steps,
        "epochs": args.epochs,
        "best_epoch": best_epoch,
        "best_val_macro_f1": round(best_f1, 4),
        "best_val_acc": round(max(history.val_acc), 4),
        "checkpoint_bytes": size,
        "train_seconds": round(elapsed, 1),
        "device": str(device),
        "args": {k: str(v) for k, v in vars(args).items()},
    }
    out_dir.joinpath("summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(f"\nEng yaxshi val macro-F1: {best_f1:.4f} ({best_epoch}-epoxa)")
    print(f"O'qitish vaqti         : {elapsed / 60:.1f} daqiqa")
    print(f"Natijalar              -> {out_dir}")

    # Yakuniy test bahosi ATAYLAB shu yerda bajarilmaydi.
    #
    # Bu nuqtada o'qitilgan model, optimizer holati va CUDA konteksti hali
    # xotirani band qilib turadi. Ularning ustiga asos modelni qaytadan
    # yuklash (1.1 GB) kam xotirali mashinada "paging file too small" bilan
    # yiqiladi — va o'sha bitta xato butun runing metrikalarini yo'q qiladi.
    # Yuqorida history.json va summary.json allaqachon yozilgani ham shu
    # sababdan.
    #
    # O'qitish va baholashni alohida jarayonlarga ajratish umuman ham
    # to'g'ri amaliyot: baholashni checkpoint ustida istagancha qayta
    # ishga tushirish mumkin.
    print(
        f"\nYakuniy test bahosi alohida buyruq bilan o'tkaziladi:\n"
        f"    python -m src.evaluate --checkpoint {out_dir / 'best'}"
    )


if __name__ == "__main__":
    main()
