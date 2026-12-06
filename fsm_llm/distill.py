"""Distillazione (SPEC §5 Fase B): loss dello studente

    L_tot = L_composita + α·L_state + β·L_KL(T) + λ·L_ponder

dove:
  * ``L_composita`` — CE output + CE fase + BCE confidenza + CE router
    (da ``FSMLLM.forward_train``);
  * ``L_KL`` — KL(teacher ‖ studente) sulle posizioni di risposta valide, con
    temperatura ``--temperature`` (default 2.0) e scaling T² (Hinton et al.):
    la temperatura appiana le distribuzioni e trasferisce più informazione;
  * ``L_state`` — MSE tra R_contesto finale dello studente (quantizzato) e la
    proiezione lineare imparata dello "stato compresso" del teacher (pooling
    medio della memoria dell'encoder): allinea il registro di stato, non solo
    i logits;
  * ``L_ponder`` — surrogate di E[T]: numero atteso di passi eseguito sotto il
    modello di confidenza (probabilità di non aver ancora fatto halt), normalizzato
    in [0,1]. Penalizza dolcemente i passi sprecati (λ piccolo: la BCE sulla
    confidenza resta il termine dominante).

Teacher ``--teacher {base,forte}`` (default ``forte``, ~14M parametri): riutilizzato
da ``checkpoints/teacher_s{seed}_{scale}.pt`` se presente. Lo studente viene allenato
da zero (come il baseline) così baseline e KD sono confrontabili a parità di recipe.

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
import torch.nn as nn
import torch.nn.functional as F

from .bpe import BPETokenizer
from .data import K_TRAIN, cache_path, collate, load_or_generate
from .model import SCALES, FSMLLM, get_config
from .qat import apply_qat_
from .teacher import TeacherTransformer, get_teacher_config
from .train import BPE_PATH, CKPT_DIR, build_tokenizer
from .vocab import PAD_ID


def _to_device(batch: dict, device: str) -> dict:
    return {k: v.to(device) for k, v in batch.items() if torch.is_tensor(v)}


def kl_distill(logits_s: torch.Tensor, logits_t: torch.Tensor, mask: torch.Tensor,
               temperature: float = 1.0) -> torch.Tensor:
    """KL(teacher ‖ studente) mediata sulle posizioni valide (mask booleana su ans).

    Con ``temperature > 1`` le softmax sono appianate (Hinton): i logits sono
    divisi per T e il risultato ri-scalato per T², così il gradiente resta
    dell'order grandezza corretto al variare di T.
    """
    log_s = (logits_s / temperature).log_softmax(dim=-1)
    log_t = (logits_t / temperature).log_softmax(dim=-1)
    kl = (log_t.exp() * (log_t - log_s)).sum(dim=-1)
    return (kl * mask).sum() / mask.sum().clamp_min(1) * temperature ** 2


def ponder_cost(conf_traj: torch.Tensor) -> torch.Tensor:
    """Surrogate di E[T]/K (SPEC §5.B): passi attesi sotto il modello di confidenza.

    P(eseguire il passo t) = P(nessun halt nei passi precedenti) = prodotto delle
    (1 - sigmoid(conf_j)) per j < t. Minimizzare questo termine incoraggia l'halt
    anticipato sui casi facili, restando differenziabile (a differenza del numero
    di passi effettivo, discreto). Valori in (0, 1].
    """
    p = conf_traj.sigmoid()
    cont = torch.cumprod(1.0 - p, dim=1)  # (B,k): P(no halt fino al passo t incluso)
    before = torch.cat([torch.ones_like(cont[:, :1]), cont[:, :-1]], dim=1)
    return before.sum(dim=1).mean() / conf_traj.size(1)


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
    ap = argparse.ArgumentParser(description="FSM-LLM — distillazione (SPEC §5 Fase B)")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--train-n", type=int, default=12000)
    ap.add_argument("--val-n", type=int, default=1500)
    ap.add_argument("--k", type=int, default=K_TRAIN)
    ap.add_argument("--scale", choices=sorted(SCALES), default="step2", help="dimensione studente")
    ap.add_argument("--tokenizer", choices=["caratteri", "bpe"], default="caratteri")
    ap.add_argument("--bpe-path", type=str, default=BPE_PATH)
    ap.add_argument("--qat", action="store_true", help="QAT sullo studente (fake-quant INT8, STE)")
    ap.add_argument("--teacher", choices=["base", "forte"], default="forte")
    ap.add_argument("--teacher-epochs", type=int, default=40)
    ap.add_argument("--teacher-lr", type=float, default=1e-3)
    ap.add_argument("--teacher-ckpt", type=str, default=None,
                    help="checkpoint teacher da riutilizzare (default: checkpoints/teacher_s{seed}_{scale}.pt)")
    ap.add_argument("--temperature", type=float, default=2.0, help="temperatura di L_KL (Hinton)")
    ap.add_argument("--alpha-state", type=float, default=1.0, help="peso di L_state")
    ap.add_argument("--beta", type=float, default=1.0, help="peso di L_KL")
    ap.add_argument("--lam-ponder", type=float, default=0.05, help="peso di L_ponder (E[T])")
    ap.add_argument("--out", type=str, default=None,
                    help="default: checkpoints/{scale}_kd.pt (step2_kd.pt per lo scale step2)")
    args = ap.parse_args(argv)
    if args.out is None:
        args.out = os.path.join(CKPT_DIR, f"{args.scale}_kd.pt")

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    vocab = build_tokenizer(args)
    train_data = load_or_generate(args.train_n, args.seed, cache_path("train", args.train_n, args.seed))
    val_data = load_or_generate(args.val_n, args.seed + 1, cache_path("val", args.val_n, args.seed + 1))

    # --- teacher: riutilizzato o appena allenato ---
    teacher_path = args.teacher_ckpt or os.path.join(CKPT_DIR, f"teacher_s{args.seed}_{args.teacher}.pt")
    if os.path.exists(teacher_path):
        tk = torch.load(teacher_path, map_location=device, weights_only=False)
        teacher = TeacherTransformer(len(vocab), get_teacher_config(tk.get("teacher_scale", "base")))
        teacher.load_state_dict(tk["model"])
        print(f"teacher riutilizzato da {teacher_path}")
    else:
        teacher = TeacherTransformer(len(vocab), get_teacher_config(args.teacher)).to(device)
        n_t = sum(p.numel() for p in teacher.parameters())
        print(f"teacher '{args.teacher}': {n_t:,} parametri — alleno ora")
        train_teacher(teacher, train_data, val_data, vocab, device,
                      args.teacher_epochs, args.teacher_lr, args.batch, args.seed)
        out_dir = os.path.dirname(teacher_path)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        torch.save({"model": teacher.state_dict(), "teacher_scale": args.teacher}, teacher_path)
    teacher = teacher.to(device)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    # --- studente FSM: L_composita + α·L_state + β·L_KL(T) + λ·L_ponder ---
    student = FSMLLM(len(vocab), get_config(args.scale)).to(device)
    if args.qat:
        apply_qat_(student)
        print("QAT attivo sullo studente: pesi Linear simulati in INT8 (STE)")
    n_params = sum(p.numel() for p in student.parameters())
    print(f"studente {args.scale}: {n_params:,} parametri | T={args.temperature} | "
          f"alpha_state={args.alpha_state} beta={args.beta} lambda_ponder={args.lam_ponder} | "
          f"device={device}")

    # Proiezione teacher→stato per L_state (artefatto della distillazione, non va nel ckpt)
    state_proj = nn.Linear(teacher.cfg.d_model, student.cfg.d_state).to(device)
    opt = torch.optim.Adam(
        list(student.parameters()) + list(state_proj.parameters()), lr=args.lr
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.epochs, 1))
    best_val = float("inf")
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        student.train()
        order = torch.randperm(
            len(train_data), generator=torch.Generator().manual_seed(args.seed + epoch)
        )
        running, kl_run, state_run, ponder_run, n_batches = 0.0, 0.0, 0.0, 0.0, 0
        for i in range(0, len(train_data), args.batch):
            examples = [train_data[j] for j in order[i : i + args.batch].tolist()]
            b = _to_device(collate(examples, vocab, k=args.k), device)
            loss, _, extras = student.forward_train(b, return_extras=True)
            with torch.no_grad():
                logits_t, h_t = teacher(b["enc"], b["mask"], b["ans"], return_hidden=True)
            l_kl = kl_distill(extras["logits"], logits_t, b["ans"] != PAD_ID,
                              temperature=args.temperature)
            ar = torch.arange(b["enc"].size(0), device=device)
            idx = (b["S"] - 1).clamp_min(0)
            ctx_final = extras["ctx_traj"][ar, idx]  # R_contesto al passo di halt target
            l_state = F.mse_loss(state_proj(h_t), ctx_final)
            l_ponder = ponder_cost(extras["conf_traj"])
            total = (loss + args.alpha_state * l_state + args.beta * l_kl
                     + args.lam_ponder * l_ponder)
            opt.zero_grad(set_to_none=True)
            total.backward()
            torch.nn.utils.clip_grad_norm_(
                list(student.parameters()) + list(state_proj.parameters()), 1.0
            )
            opt.step()
            running += loss.item()
            kl_run += l_kl.item()
            state_run += l_state.item()
            ponder_run += l_ponder.item()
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
        nb = max(n_batches, 1)
        print(
            f"epoch {epoch:3d} | train {running / nb:.4f} | L_KL {kl_run / nb:.4f} | "
            f"L_state {state_run / nb:.4f} | L_ponder {ponder_run / nb:.4f} | "
            f"val {val_loss:.4f} | {time.time() - t0:.0f}s",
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