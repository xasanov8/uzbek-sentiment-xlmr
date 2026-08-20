"""
Delta checkpointdan mustaqil (standalone) checkpoint yasash — oqim tarzida.

## Muammo

`load_checkpoint()` delta'ni qo'yishdan oldin asos `xlm-roberta-base`
modelini yuklaydi. U 278M parametr, fp32 da **1.1 GB**. 8 GB RAM li
mashinada brauzer ochiq turganda bu yuklash `Segmentation fault` beradi
— ya'ni o'qitilgan model bor, lekin undan foydalanib bo'lmaydi.

## Yechim

Asos modelni **xotiraga to'liq yuklamasdan** qayta ishlash. `safetensors`
faylni tenzor-ma-tenzor, hatto qator-ma-qator o'qish imkonini beradi
(`safe_open` + `get_slice`). Shu bilan:

  1. har bir tenzor navbatma-navbat o'qiladi
  2. embedding jadvali faqat kerakli qatorlar bo'yicha, bo'laklab yig'iladi
  3. o'qitilgan tenzorlar delta'dan olinadi
  4. natija bitta ixcham faylga yoziladi

Xotira cho'qqisi: eng katta bo'lak hajmi, ya'ni ~60 MB.

## Natija

    asos model + delta : 1064 MB + 136 MB, yuklashda ~2 GB cho'qqi
    standalone         :  ~190 MB, yuklashda ~400 MB cho'qqi

Undan keyin `python -m src.evaluate --checkpoint <standalone>` oddiy
noutbukda ham ishlaydi.

    python scripts/export_standalone.py \\
        --checkpoint reports/xlm-roberta-base/best \\
        --out reports/xlm-roberta-base/standalone
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.checkpoint import DELTA_FILE, META_FILE, VOCAB_FILE  # noqa: E402
from src.vocab import load_vocab_map  # noqa: E402

# Asos checkpointda bor, lekin tasniflash modelida ishlatilmaydigan qismlar.
SKIP_PREFIXES = ("lm_head.", "roberta.pooler.")
EMBEDDING_KEY = "roberta.embeddings.word_embeddings.weight"
ROW_CHUNK = 20_000  # 20k x 768 x 4 bayt = ~61 MB


def find_base_safetensors(model_id: str) -> Path:
    """HuggingFace keshidan asos model faylini topadi."""
    cache = os.getenv("HF_HOME") or os.path.expanduser("~/.cache/huggingface")
    folder = "models--" + model_id.replace("/", "--")
    pattern = os.path.join(cache, "hub", folder, "**", "*.safetensors")
    matches = sorted(glob.glob(pattern, recursive=True))
    if not matches:
        raise FileNotFoundError(
            f"{model_id} keshda topilmadi. Avval bir marta yuklab oling:\n"
            f"    python -c \"from transformers import AutoModel; "
            f"AutoModel.from_pretrained('{model_id}')\""
        )
    return Path(matches[0])


def gather_embedding_rows(handle, kept_ids: list[int]) -> torch.Tensor:
    """Embedding jadvalidan kerakli qatorlarni bo'laklab yig'adi.

    Butun jadval (250002 x 768 = 768 MB) hech qachon xotiraga
    chiqarilmaydi — faqat ROW_CHUNK qatorli oyna.
    """
    slice_handle = handle.get_slice(EMBEDDING_KEY)
    total_rows, dim = slice_handle.get_shape()

    wanted = torch.tensor(kept_ids, dtype=torch.long)
    out = torch.empty((len(kept_ids), dim), dtype=torch.float32)

    filled = 0
    for start in range(0, total_rows, ROW_CHUNK):
        stop = min(start + ROW_CHUNK, total_rows)
        # Shu oynaga tushadigan kerakli id lar
        mask = (wanted >= start) & (wanted < stop)
        if not mask.any():
            continue
        block = slice_handle[start:stop]              # faqat shu qatorlar o'qiladi
        local = wanted[mask] - start
        picked = block.index_select(0, local).to(torch.float32)
        count = picked.shape[0]
        out[filled : filled + count] = picked
        filled += count
        del block, picked

    if filled != len(kept_ids):
        raise RuntimeError(f"kutilgan {len(kept_ids)} qator, yig'ilgani {filled}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Mustaqil checkpoint yasash")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dtype", choices=["float16", "float32"], default="float16")
    args = parser.parse_args()

    ckpt = Path(args.checkpoint)
    meta = json.loads((ckpt / META_FILE).read_text(encoding="utf-8"))
    base_file = find_base_safetensors(meta["base_model"])
    print(f"Asos model : {base_file.name} "
          f"({base_file.stat().st_size / 2**20:.0f} MB)")

    vocab_file = ckpt / VOCAB_FILE
    kept_ids = None
    if vocab_file.exists():
        kept_ids, stats = load_vocab_map(vocab_file)
        print(f"Lug'at     : {stats['old_vocab_size']:,} -> {len(kept_ids):,} token")

    delta = load_file(str(ckpt / DELTA_FILE))
    print(f"Delta      : {len(delta)} ta o'qitilgan tenzor")

    out_dtype = getattr(torch, args.dtype)
    result: dict[str, torch.Tensor] = {}
    copied = replaced = 0

    with safe_open(str(base_file), framework="pt") as handle:
        for key in handle.keys():
            if any(key.startswith(p) for p in SKIP_PREFIXES):
                continue

            if key in delta:
                # O'qitilgan tenzor — asosdagisi eskirgan
                result[key] = delta[key].to(out_dtype).contiguous()
                replaced += 1
                continue

            if kept_ids is not None and key == EMBEDDING_KEY:
                tensor = gather_embedding_rows(handle, kept_ids)
                print(f"  embedding qisqartirildi -> {tuple(tensor.shape)}")
            else:
                tensor = handle.get_tensor(key)

            result[key] = tensor.to(out_dtype).contiguous()
            copied += 1
            del tensor

    # Delta'da bor, lekin asosda yo'q tenzorlar (tasniflagich qatlamlari)
    for key, tensor in delta.items():
        if key not in result:
            result[key] = tensor.to(out_dtype).contiguous()
            replaced += 1

    args.out.mkdir(parents=True, exist_ok=True)
    save_file(result, str(args.out / "model.safetensors"), metadata={"format": "pt"})

    total_params = sum(t.numel() for t in result.values())
    size_mb = (args.out / "model.safetensors").stat().st_size / 2**20
    print(f"\nAsosdan ko'chirildi : {copied} ta tenzor")
    print(f"Delta'dan olindi    : {replaced} ta tenzor")
    print(f"Jami parametr       : {total_params:,}")
    print(f"Fayl hajmi          : {size_mb:.0f} MB ({args.dtype})")

    # config, tokenizer va lug'at xaritasini ko'chiramiz
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json",
                 "special_tokens_map.json", "sentencepiece.bpe.model", VOCAB_FILE):
        src = ckpt / name
        if src.exists():
            shutil.copy2(src, args.out / name)

    print(f"\n-> {args.out}")
    print("Endi shu papkani to'g'ridan-to'g'ri ishlatish mumkin:")
    print(f"    python -m src.evaluate --checkpoint {args.out}")


if __name__ == "__main__":
    main()
