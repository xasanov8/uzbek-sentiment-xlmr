"""
Checkpoint saqlash va yuklash — "delta" usuli.

## Muammo

Bu loyiha 8 GB RAM va 4 GB VRAM li noutbukda o'qitilgan. Windows WDDM
drayveri GPU ajratmalarini tizim xotirasi bilan qoplaydi, ya'ni 2 GB VRAM
egallash taxminan shuncha host commit ham talab qiladi. `save_pretrained()`
esa buning ustiga butun state_dict'ni fp32 da host xotiraga ko'chiradi va
serializatsiya uchun yana bir nusxa oladi.

Natija: jarayon epoxa oxirida, saqlash paytida `Segmentation fault` bilan
o'lardi.

## Yechim

Model parametrlarining faqat bir qismi o'qitiladi — embedding jadvali va
pastki transformer bloklari muzlatilgan, ya'ni ular ochiq
`xlm-roberta-base` checkpointidagi bilan **bayt-ma-bayt bir xil**.
Ularni qayta saqlashning ma'nosi yo'q.

Shu sababli bu yerda faqat o'zgargan parametrlar fp16 da saqlanadi:

    to'liq checkpoint : ~1.1 GB   (278M x fp32)
    delta checkpoint  :  ~140 MB  (o'qitilgan parametrlar x fp16)

Yuklashda asos model HuggingFace keshidan olinadi va ustiga delta
qo'yiladi. Bu LoRA adapterlari bilan bir xil g'oya, faqat past darajali
yoyilma o'rniga to'liq qatlamlar saqlanadi.

## Lug'at xaritasi

Agar o'qitishda lug'at qisqartirilgan bo'lsa (`src/vocab.py`), embedding
jadvalining o'lchami asos modeldagidan farq qiladi. Shuning uchun
`vocab_map.json` checkpointning ajralmas qismi: delta'ni qo'yishdan
**oldin** asos modelning embeddinglari xuddi o'qitishdagidek
qisqartiriladi.

## Cheklov

Yuklash uchun asos model mahalliy keshda yoki internetda mavjud bo'lishi
shart. To'liq mustaqil checkpoint kerak bo'lsa `export_full_checkpoint()`.
"""
from __future__ import annotations

import gc
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

DELTA_FILE = "delta.safetensors"
META_FILE = "delta_meta.json"
VOCAB_FILE = "vocab_map.json"


def save_checkpoint(
    model,
    tokenizer,
    out_dir: Path,
    base_model: str,
    vocab_map: Path | None = None,
) -> int:
    """O'qitilgan (muzlatilmagan) parametrlarni fp16 da saqlaydi.

    Saqlangan fayl hajmini baytlarda qaytaradi.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    trainable_names = {
        name for name, param in model.named_parameters() if param.requires_grad
    }

    # Tenzor-ma-tenzor ko'chiramiz: butun state_dict'ni birdan CPU'ga
    # olib chiqsak, xotira cho'qqisi yana o'sha muammoga olib keladi.
    delta: dict[str, torch.Tensor] = {}
    for name, tensor in model.state_dict().items():
        if name in trainable_names:
            delta[name] = tensor.detach().to("cpu", torch.float16).contiguous()

    path = out_dir / DELTA_FILE
    save_file(delta, str(path), metadata={"format": "pt"})
    size = path.stat().st_size
    del delta
    gc.collect()

    (out_dir / META_FILE).write_text(
        json.dumps(
            {
                "base_model": base_model,
                "num_trainable_tensors": len(trainable_names),
                "dtype": "float16",
                "pruned_vocab": vocab_map is not None,
                "note": "Faqat o'qitilgan parametrlar. Qolgani base_model'dan yuklanadi.",
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    if vocab_map is not None:
        shutil.copy2(vocab_map, out_dir / VOCAB_FILE)

    model.config.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    return size


def load_checkpoint(checkpoint_dir: Path, device: torch.device | str = "cpu"):
    """Asos modelni yuklab, ustiga delta'ni qo'yadi.

    `(model, tokenizer, remapper)` qaytaradi. Lug'at qisqartirilmagan
    bo'lsa `remapper` None bo'ladi.
    """
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    checkpoint_dir = Path(checkpoint_dir)
    config = json.loads((checkpoint_dir / "config.json").read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir)

    # --- Mustaqil checkpoint ---
    # scripts/export_standalone.py yasagan papkada delta emas, to'liq
    # (lekin allaqachon qisqartirilgan) model yotadi. Bunday holda asos
    # modelni umuman yuklash shart emas: ~2 GB o'rniga ~400 MB.
    if not (checkpoint_dir / META_FILE).exists():
        model = AutoModelForSequenceClassification.from_pretrained(checkpoint_dir)
        model = model.float()
        remapper = None
        vocab_file = checkpoint_dir / VOCAB_FILE
        if vocab_file.exists():
            from src.vocab import VocabRemapper, load_vocab_map

            kept_ids, _ = load_vocab_map(vocab_file)
            remapper = VocabRemapper(kept_ids, len(tokenizer))
        gc.collect()
        return model.to(device).eval(), tokenizer, remapper

    # --- Delta checkpoint ---
    meta = json.loads((checkpoint_dir / META_FILE).read_text(encoding="utf-8"))

    # Asos model fp16 da yuklanadi, keyin (lug'at qisqartirilgandan so'ng)
    # fp32 ga qaytariladi.
    #
    # Nima uchun: bu yerdagi xotira cho'qqisi — 278M parametrli asos model.
    # fp32 da u 1.1 GB, fp16 da 550 MB. Qisqartirishdan keyin model 98M ga
    # tushadi va fp32 ga qaytarish arzon (390 MB). Ya'ni fp16 faqat eng
    # og'ir bir necha soniyaga qo'llanadi.
    #
    # Bu shunchaki optimizatsiya emas: 8 GB RAM li mashinada brauzer ochiq
    # turganda fp32 yuklash "paging file too small" bilan yiqiladi.
    model = AutoModelForSequenceClassification.from_pretrained(
        meta["base_model"],
        num_labels=len(config["id2label"]),
        id2label={int(k): v for k, v in config["id2label"].items()},
        label2id=config["label2id"],
        dtype=torch.float16,
    )

    # Tartib muhim: embeddinglar avval qisqartiriladi, delta undan keyin
    # qo'yiladi — aks holda tenzor o'lchamlari mos kelmaydi.
    remapper = None
    vocab_file = checkpoint_dir / VOCAB_FILE
    if vocab_file.exists():
        from src.vocab import VocabRemapper, load_vocab_map, shrink_embeddings

        kept_ids, _ = load_vocab_map(vocab_file)
        shrink_embeddings(model, kept_ids)
        remapper = VocabRemapper(kept_ids, len(tokenizer))

    # Delta ham fp16 da saqlangan — model hozir fp16 da, turlari mos.
    delta = load_file(str(checkpoint_dir / DELTA_FILE))

    _, unexpected = model.load_state_dict(delta, strict=False)
    if unexpected:
        raise ValueError(f"checkpointda ortiqcha kalitlar: {unexpected[:5]}")
    # Yetishmayotgan kalitlar — muzlatilgan parametrlar, ular asos
    # modeldan keldi. Bu kutilgan holat.

    del delta
    gc.collect()

    # Endi model 98M parametrga tushdi — fp32 ga qaytarish xavfsiz.
    # CPU'da fp16 inference qo'llab-quvvatlanmaydigan operatsiyalar bor,
    # shuning uchun bu qadam shart.
    model = model.float()
    gc.collect()
    return model.to(device).eval(), tokenizer, remapper


def export_full_checkpoint(checkpoint_dir: Path, out_dir: Path) -> None:
    """Delta'ni to'liq, mustaqil HuggingFace checkpointiga aylantiradi.

    Xotirasi ko'proq mashinada ishlatiladi. Diqqat: lug'at qisqartirilgan
    bo'lsa, natijadagi model ham qisqartirilgan lug'at bilan qoladi va
    `vocab_map.json` baribir kerak bo'ladi.
    """
    model, tokenizer, _ = load_checkpoint(checkpoint_dir, "cpu")
    out_dir = Path(out_dir)
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    vocab_file = Path(checkpoint_dir) / VOCAB_FILE
    if vocab_file.exists():
        shutil.copy2(vocab_file, out_dir / VOCAB_FILE)
