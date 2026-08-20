"""
Lug'atni qisqartirish (vocabulary pruning).

## G'oya

XLM-RoBERTa base'ning 278M parametridan **192M**'i — bu embedding jadvali:
250 002 token x 768 o'lcham. U 100 ta tilni qamrab oladi: xitoy iyeroglifi,
arab yozuvi, dev nagari, tay alifbosi va hokazo.

Bizning korpusimiz — o'zbekcha mahsulot sharhlari (lotin + kirill + biroz
ruscha). Butun 352 000 ta sharhni tokenizatsiya qilib ko'rsak, ulardagi
noyob tokenlar soni 250 000 emas, bir necha o'n mingdan iborat. Qolgan
tokenlarning embeddinglari GPU'da joy egallaydi, lekin hech qachon
ishlatilmaydi.

Yechim: faqat korpusda uchraydigan tokenlarni qoldirish.

    250 002 token -> ~N token
    embedding     : 192M -> ~M parametr
    model         : 278M -> ~K parametr

Bu past resursli tillar uchun keng qo'llaniladigan usul — model sifatini
o'zgartirmaydi (o'chirilgan qatorlar baribir ishlatilmasdi), lekin xotirani
sezilarli bo'shatadi.

## Amalga oshirish

Tokenizator o'zgarishsiz qoladi (SentencePiece modelini qayta qurish
murakkab va xatoga moyil). Buning o'rniga tokenizatsiyadan keyin
`input_ids` kichik lug'at indekslariga o'tkaziladi:

    tokenizer -> eski id lar -> lookup jadval -> yangi id lar -> model

Ro'yxatdan tushgan tokenlar `<unk>` ga o'tadi. Korpus butun 352k sharhdan
qurilgani uchun test to'plamidagi OOV darajasi juda past bo'ladi — bu
raqam `vocab_map.json` da saqlanadi.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import torch

# XLM-R maxsus tokenlari — korpusda uchramasa ham har doim saqlanadi.
# 0=<s>  1=<pad>  2=</s>  3=<unk>  ...  250001=<mask>
ALWAYS_KEEP = (0, 1, 2, 3)
UNK_OLD_ID = 3
PAD_OLD_ID = 1


def collect_used_ids(
    texts: list[str], tokenizer, batch_size: int = 2000, min_count: int = 1
) -> tuple[list[int], Counter]:
    """Korpusda uchraydigan token id larini yig'adi."""
    counts: Counter = Counter()
    for start in range(0, len(texts), batch_size):
        chunk = texts[start : start + batch_size]
        encoded = tokenizer(chunk, add_special_tokens=True)["input_ids"]
        for ids in encoded:
            counts.update(ids)

    kept = {i for i in ALWAYS_KEEP}
    kept |= {tid for tid, c in counts.items() if c >= min_count}
    # <mask> tokeni — tokenizator uni maxsus deb biladi, saqlab qo'yamiz
    if tokenizer.mask_token_id is not None:
        kept.add(tokenizer.mask_token_id)
    return sorted(kept), counts


def build_lookup(kept_ids: list[int], old_vocab_size: int) -> torch.Tensor:
    """Eski id -> yangi id jadvali. Ro'yxatda yo'q tokenlar <unk> ga ketadi."""
    new_unk = kept_ids.index(UNK_OLD_ID)
    lookup = torch.full((old_vocab_size,), new_unk, dtype=torch.long)
    for new_id, old_id in enumerate(kept_ids):
        lookup[old_id] = new_id
    return lookup


def save_vocab_map(path: Path, kept_ids: list[int], stats: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(
        json.dumps({"kept_ids": kept_ids, "stats": stats}, indent=2),
        encoding="utf-8",
    )


def load_vocab_map(path: Path) -> tuple[list[int], dict]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return payload["kept_ids"], payload["stats"]


def shrink_embeddings(model, kept_ids: list[int]) -> tuple[int, int]:
    """Modelning embedding jadvalini faqat kerakli qatorlargacha qisqartiradi.

    (eski parametr soni, yangi parametr soni) qaytaradi.
    """
    embeddings = model.base_model.embeddings.word_embeddings
    old_total = sum(p.numel() for p in model.parameters())

    index = torch.tensor(kept_ids, dtype=torch.long, device=embeddings.weight.device)
    new_weight = embeddings.weight.data.index_select(0, index).clone()

    new_pad = kept_ids.index(PAD_OLD_ID)
    new_embeddings = torch.nn.Embedding(
        len(kept_ids), new_weight.shape[1], padding_idx=new_pad
    )
    new_embeddings.weight.data = new_weight
    new_embeddings.to(embeddings.weight.device)

    model.base_model.embeddings.word_embeddings = new_embeddings
    model.config.vocab_size = len(kept_ids)
    model.config.pad_token_id = new_pad

    new_total = sum(p.numel() for p in model.parameters())
    return old_total, new_total


class VocabRemapper:
    """Collate natijasidagi input_ids ni kichik lug'atga o'tkazadi."""

    def __init__(self, kept_ids: list[int], old_vocab_size: int) -> None:
        self.lookup = build_lookup(kept_ids, old_vocab_size)
        self.new_pad = kept_ids.index(PAD_OLD_ID)
        self.new_unk = kept_ids.index(UNK_OLD_ID)

    def __call__(self, batch: dict) -> dict:
        batch["input_ids"] = self.lookup[batch["input_ids"]]
        return batch

    def oov_rate(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> float:
        """Padding'ni hisobga olmagan holda <unk> ga aylangan tokenlar ulushi."""
        mapped = self.lookup[input_ids]
        real = attention_mask.bool()
        was_unk = input_ids == UNK_OLD_ID
        became_unk = (mapped == self.new_unk) & real & ~was_unk
        return became_unk.sum().item() / max(1, real.sum().item())
