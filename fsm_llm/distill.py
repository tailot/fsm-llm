"""Distillazione ridotta (Binario 2): validazione economica della roadmap (SPEC §5 Fase B).

Domanda dell'esperimento: la distillazione da un teacher Transformer migliora il
modello FSM compatto, in particolare sull'aritmetica modulare (dove lo Step 1 era
debole)? Loss dello studente: la loss composita di training (CE output + CE fase +
BCE confidenza) più L_KL = KL(teacher || studente) sulle posizioni di risposta
valide (posizioni allineate 1:1, mask sui pad). L_state e L_ponder della SPEC §5
restano fuori: qui si misura il contributo di L_KL da sola.

Uso:
    python -m fsm_llm.distill --seed 1234
    # poi valutare come al solito:
    python -m fsm_llm.evaluate --ckpt checkpoints/step2_kd.pt --seed 1234 --out checkpoints/step2_kd_results.json
"""

from __future__ import annotations

import argparse
import os
import random
import time

import torch
import torch.nn.functional as F

from .data import K_TRAIN, collate, load_or_generate
from .model import FSMLLM
from .teacher import TeacherTransformer
from .train import CKPT_DIR, _cache_path
from .vocab import PAD_ID, Vocab


def _to_device(batch: dict, device: str) -> dict:
    return {k: v.to(device) for k, v in batch.items() if torch.is_tensor(v)}


def kl_distill(logits_s: torch.Tensor, logits_t: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """KL(teacher || studente) mediata sulle posizioni valide (mask booleana su ans)."""
    log_s = logits_s.log_softmax(dim=-1)
    log_t = logits_t.log_softmax(dim=-1)
    kl = (log_t.exp() * (log_t - log_s)).sum(dim=-1)
    return (kl * mask).sum() / mask.sum().clamp_min(1)


@torch.no_grad()
def _teacher_val_loss(teacher, val_data, vocab, device, batch_size: int) -> float:
    teacher.eval()
    total, count = 0.0, 0
    for i in range(0, len(val_data), batch_size):
        b = _to_device(collate(val_data[i : i + batch_size], vocab, k=1), device)
        logits = teacher(b["enc"], b["mask"], b["ans"])
        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)), b["ans"].reshape(-1), ignore_index=PAD_ID
        )
        total += loss.item() * b["ans"].size(0)
        count += b["ans"].size(0)
    teacher.train()
    return total / max(count, 1)


def train_teacher(teacher, train_data, val_data, vocab, device, epochs: int, lr: float,
                  batch_size: int, seed: int) -> None:
    opt = torch.optim.Adam(teacher.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        teacher.train()
        order = torch.randperm(
            len(train_data), generator=torch.Generator().manual_seed(seed + epoch)
        )
        running, n_batches = 0.0, 0
        for i in range(0, len(train_data), batch_size):
            examples = [train_data[j] for j in order[i : i + batch_size].tolist()]
            b = _to_device(collate(examples, vocab, k=1), device)
            logits = teacher(b["enc"], b["mask"], b["ans"])
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)), b["ans"].reshape(-1), ignore_index=PAD_ID
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(teacher.parameters(), 1.0)
            opt.step()
            running += loss.item()
            n_batches += 1
        sched.step()
        val = _teacher_val_loss(teacher, val_data, vocab, device, batch_size)
        print(
            f"teacher epoch {epoch:3d} | train {running / max(n_batches, 1):.4f} | "
            f"val {val:.4f} | {time.time() - t0:.0f}s",
            flush=True,
        )


def main(argv=None):
    ap = argparse.ArgumentParser(description="FSM-LLM — distillazione ridotta (Binario 2)")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--train-n", type=int, default=12000)
    ap.add_argument("--val-n", type=int, default=1500)
    ap.add_argument("--k", type=int, default=K_TRAIN)
    ap.add_argument("--beta", type=float, default=1.0, help="peso di L_KL nella loss dello studente")
    ap.add_argument("--teacher-epochs", type=int, default=20)
    ap.add_argument("--teacher-lr", type=float, default=1e-3)
    ap.add_argument("--teacher-ckpt", type=str, default=None,
                    help="checkpoint teacher da riutilizzare (default: checkpoints/teacher_s{seed}.pt, allenato ora se assente)")
    ap.add_argument("--out", type=str, default=os.path.join(CKPT_DIR, "step2_kd.pt"))
    args = ap.parse_args(argv)

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    vocab = Vocab()
    train_data = load_or_generate(args.train_n, args.seed, _cache_path("train", args.train_n, args.seed))
    val_data = load_or_generate(args.val_n, args.seed + 1, _cache_path("val", args.val_n, args.seed + 1))

    # --- teacher: riutilizzato o appena allenato ---
    teacher_path = args.teacher_ckpt or os.path.join(CKPT_DIR, f"teacher_s{args.seed}.pt")
    teacher = TeacherTransformer(len(vocab)).to(device)
    if os.path.exists(teacher_path):
        teacher.load_state_dict(
            torch.load(teacher_path, map_location=device, weights_only=True)["model"]
        )
        print(f"teacher riutilizzato da {teacher_path}")
    else:
        train_teacher(teacher, train_data, val_data, vocab, device,
                      args.teacher_epochs, args.teacher_lr, args.batch, args.seed)
        out_dir = os.path.dirname(teacher_path)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        torch.save({"model": teacher.state_dict()}, teacher_path)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    # --- studente FSM: loss composita + beta * L_KL ---
    student = FSMLLM(len(vocab)).to(device)
    n_params = sum(p.numel() for p in student.parameters())
    print(f"studente: {n_params:,} parametri | beta L_KL = {args.beta} | device={device}")

    opt = torch.optim.Adam(student.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.epochs, 1))
    best_val = float("inf")
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        student.train()
        order = torch.randperm(
            len(train_data), generator=torch.Generator().manual_seed(args.seed + epoch)
        )
        running, kl_run, n_batches = 0.0, 0.0, 0
        for i in range(0, len(train_data), args.batch):
            examples = [train_data[j] for j in order[i : i + args.batch].tolist()]
            b = _to_device(collate(examples, vocab, k=args.k), device)
            loss, _, logits_s = student.forward_train(b, return_logits=True)
            with torch.no_grad():
                logits_t = teacher(b["enc"], b["mask"], b["ans"])
            l_kl = kl_distill(logits_s, logits_t, b["ans"] != PAD_ID)
            total = loss + args.beta * l_kl
            opt.zero_grad(set_to_none=True)
            total.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            opt.step()
            running += loss.item()
            kl_run += l_kl.item()
            n_batches += 1
        sched.step()

        # validazione con la loss "pura", comparabile al baseline senza distillazione
        student.eval()
        val_total, val_count = 0.0, 0
        with torch.no_grad():
            for i in range(0, len(val_data), args.batch):
                b = _to_device(collate(val_data[i : i + args.batch], vocab, k=args.k), device)
                vloss, _ = student.forward_train(b)
                val_total += vloss.item() * b["ans"].size(0)
                val_count += b["ans"].size(0)
        val_loss = val_total / max(val_count, 1)
        print(
            f"epoch {epoch:3d} | train {running / max(n_batches, 1):.4f} | "
            f"L_KL {kl_run / max(n_batches, 1):.4f} | val {val_loss:.4f} | {time.time() - t0:.0f}s",
            flush=True,
        )
        if val_loss < best_val:
            best_val = val_loss
            out_dir = os.path.dirname(args.out)
            if out_dir:
                os.makedirs(out_dir, exist_ok=True)
            torch.save(
                {"model": student.state_dict(), "args": vars(args), "epoch": epoch, "val_loss": val_loss},
                args.out,
            )
    print(f"best val loss {best_val:.4f} -> {args.out}")


if __name__ == "__main__":
    main()