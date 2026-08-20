"""
Training loop — qo'lda yozilgan.

HuggingFace `Trainer` bu yerda ataylab ishlatilmagan. Trainer ishlaydi,
lekin u warmup, gradient accumulation va scheduler qadamini yashiradi —
transformer fine-tuning'da esa aynan shu uch narsa natijani hal qiladi.

Diqqat qiling: scheduler har EPOXADA emas, har QADAMDA chaqiriladi.
Transformer'da warmup qadamlar bilan o'lchanadi (odatda birinchi 6-10%
qadam), epoxalar bilan emas.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import torch
from torch import nn
from torch.utils.data import DataLoader


@dataclass
class EpochStats:
    loss: float
    accuracy: float
    macro_f1: float
    seconds: float


@dataclass
class History:
    train_loss: list[float] = field(default_factory=list)
    train_acc: list[float] = field(default_factory=list)
    val_loss: list[float] = field(default_factory=list)
    val_acc: list[float] = field(default_factory=list)
    val_f1: list[float] = field(default_factory=list)
    lr: list[float] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {k: getattr(self, k) for k in
                ("train_loss", "train_acc", "val_loss", "val_acc", "val_f1", "lr")}


def macro_f1_score(preds: torch.Tensor, targets: torch.Tensor, num_classes: int) -> float:
    """Macro-F1 — sinflar bo'yicha o'rtacha F1.

    Accuracy emas, aynan shu metrikaga qarab eng yaxshi checkpoint tanlanadi:
    neytral sinf eng qiyin, va accuracy uni butunlay yo'qotgan modelni ham
    yaxshi ko'rsatishi mumkin. Macro-F1 esa buni darhol jazolaydi.
    """
    f1s = []
    for c in range(num_classes):
        tp = ((preds == c) & (targets == c)).sum().item()
        fp = ((preds == c) & (targets != c)).sum().item()
        fn = ((preds != c) & (targets == c)).sum().item()
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
    return sum(f1s) / len(f1s)


def build_lr_lambda(total_steps: int, warmup_ratio: float = 0.06):
    """Linear warmup -> linear decay.

    Warmup nima uchun kerak: fine-tuning boshida tasniflagich qatlami
    tasodifiy, uning gradienti katta. To'liq lr bilan birinchi qadamlar
    oldindan o'qitilgan og'irliklarni buzib yuboradi. Warmup lr'ni noldan
    asta ko'taradi va shu zarbani yumshatadi.
    """
    warmup_steps = max(1, int(total_steps * warmup_ratio))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return step / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(0.0, 1.0 - progress)

    return lr_lambda


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    device: torch.device,
    num_classes: int,
    scaler: torch.amp.GradScaler | None = None,
    accumulation_steps: int = 1,
    max_grad_norm: float = 1.0,
    log_every: int = 100,
) -> EpochStats:
    model.train()

    running_loss = 0.0
    seen = 0
    all_preds: list[torch.Tensor] = []
    all_targets: list[torch.Tensor] = []
    start = time.perf_counter()

    optimizer.zero_grad(set_to_none=True)

    for step, batch in enumerate(loader):
        labels = batch.pop("labels").to(device, non_blocking=True)
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}

        with torch.amp.autocast(device_type=device.type, enabled=scaler is not None):
            logits = model(**batch).logits
            loss = nn.functional.cross_entropy(logits, labels)
            # Gradient accumulation: N ta kichik batchni bitta katta batch
            # kabi ko'rsatamiz. 4 GB VRAM'da batch=64 sig'maydi, lekin
            # batch=16 x 4 qadam bir xil natija beradi. Loss bo'linishi shart —
            # aks holda effektiv lr N barobar oshib ketadi.
            loss = loss / accumulation_steps

        if scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()

        # Og'irliklar har accumulation_steps qadamda bir marta yangilanadi.
        is_update_step = (step + 1) % accumulation_steps == 0 or (step + 1) == len(loader)
        if is_update_step:
            if scaler is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()  # <- har QADAMDA, har epoxada emas

        batch_size = labels.size(0)
        running_loss += loss.item() * accumulation_steps * batch_size
        seen += batch_size
        preds = logits.detach().argmax(dim=1)
        all_preds.append(preds.cpu())
        all_targets.append(labels.cpu())

        if log_every and step % log_every == 0:
            acc = (torch.cat(all_preds) == torch.cat(all_targets)).float().mean().item()
            print(
                f"    step {step:>4}/{len(loader)}  loss={loss.item() * accumulation_steps:.4f}  "
                f"acc={acc:.3f}  lr={scheduler.get_last_lr()[-1]:.2e}",
                flush=True,
            )

    preds = torch.cat(all_preds)
    targets = torch.cat(all_targets)
    return EpochStats(
        loss=running_loss / seen,
        accuracy=(preds == targets).float().mean().item(),
        macro_f1=macro_f1_score(preds, targets, num_classes),
        seconds=time.perf_counter() - start,
    )


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    num_classes: int,
    use_amp: bool = False,
) -> tuple[EpochStats, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Baholash.

    use_amp — baholashni ham fp16 da bajaradi. Bu shunchaki tezlik uchun
    emas: fp32 forward butunlay boshqa CUDA kernellarini talab qiladi va
    ular birinchi ishlatilganda yuklanadi. Xotirasi tor mashinada aynan
    shu yuklash jarayoni segmentation fault berdi. Bir xil kernellardan
    foydalanish o'qitish va baholashni bir xil yo'lda ushlab turadi.
    """
    model.eval()

    running_loss = 0.0
    seen = 0
    all_preds: list[torch.Tensor] = []
    all_targets: list[torch.Tensor] = []
    all_probs: list[torch.Tensor] = []
    start = time.perf_counter()

    for batch in loader:
        labels = batch.pop("labels").to(device, non_blocking=True)
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}

        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(**batch).logits
        logits = logits.float()
        loss = nn.functional.cross_entropy(logits, labels)

        probs = torch.softmax(logits, dim=1)
        running_loss += loss.item() * labels.size(0)
        seen += labels.size(0)
        all_preds.append(probs.argmax(dim=1).cpu())
        all_targets.append(labels.cpu())
        all_probs.append(probs.cpu())

    preds = torch.cat(all_preds)
    targets = torch.cat(all_targets)
    stats = EpochStats(
        loss=running_loss / seen,
        accuracy=(preds == targets).float().mean().item(),
        macro_f1=macro_f1_score(preds, targets, num_classes),
        seconds=time.perf_counter() - start,
    )
    return stats, preds, targets, torch.cat(all_probs)
