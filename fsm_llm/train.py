"""Training FSM-LLM (SPEC §7): nucleo theta, adapter di dominio phi_d, decodificatore g_psi.

Loss composita (SPEC §5.B): CE sull'output + CE sulla schedule delle fasi + BCE
sulla confidenza (halt) + CE sul router (supervisione diretta di R_domain, senza
la quale il routing non si addestrava — vedi README). L_state e L_KL (tracce del
teacher) e L_ponder si aggiungono in fase di distillazione (``fsm_llm.distill``).

Opzioni Step 2:
  * ``--scale step2``   — modello da ~7.3M parametri (target SPEC §3.1);
  * ``--tokenizer bpe`` — vocabolario BPE da 256 token (``fsm_llm.bpe``);
  * ``--qat``           — quantization-aware training: pesi Linear con
                          fake-quant INT8 e Straight-Through Estimator.
"""

from __future__ import annotations

import argparse
import os
import random
import time

import torch

from .bpe import BPETokenizer
from .data import K_TRAIN, cache_path, collate, load_or_generate
from .model import SCALES, FSMLLM, get_config
from .qat import apply_qat_
from .vocab import Vocab

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CKPT_DIR = os.path.join(_ROOT, "checkpoints")
BPE_PATH = os.path.join(_ROOT, "assets", "bpe256.json")


def build_tokenizer(args):
    """Costruisce il vocabolario: caratteri (default) oppure BPE da file."""
    if args.tokenizer == "bpe":
        if not os.path.exists(args.bpe_path):
            raise SystemExit(
                f"file BPE non trovato: {args.bpe_path} — crearlo con: python -m fsm_llm.bpe"
            )
        return BPETokenizer.load(args.bpe_path)
    return Vocab()


def build_datasets(args):
    train = load_or_generate(args.train_n, args.seed, cache_path("train", args.train_n, args.seed))
    val = load_or_generate(args.val_n, args.seed + 1, cache_path("val", args.val_n, args.seed + 1))
    return train, val


def _to_device(batch: dict, device: str) -> dict:
    return {k: v.to(device) for k, v in batch.items() if torch.is_tensor(v)}


@torch.no_grad()
def evaluate_loss(model, data, vocab, args, device) -> float:
    model.eval()
    total, count = 0.0, 0
    for i in range(0, len(data), args.batch):
        batch = collate(data[i : i + args.batch], vocab, k=args.k)
        loss, _ = model.forward_train(_to_device(batch, device))
        total += loss.item() * len(batch["ans"])
        count += len(batch["ans"])
    model.train()
    return total / max(count, 1)


def main(argv=None):
    ap = argparse.ArgumentParser(description="FSM-LLM — training (Step 1/2)")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--train-n", type=int, default=12000)
    ap.add_argument("--val-n", type=int, default=1500)
    ap.add_argument("--k", type=int, default=K_TRAIN)
    ap.add_argument("--scale", choices=sorted(SCALES), default="step2",
                    help="dimensione del modello (SPEC §3.1): piccolo ~0.9M, step2 ~7.3M")
    ap.add_argument("--tokenizer", choices=["caratteri", "bpe"], default="caratteri")
    ap.add_argument("--bpe-path", type=str, default=BPE_PATH)
    ap.add_argument("--qat", action="store_true",
                    help="quantization-aware training (fake-quant INT8 dei pesi Linear, STE)")
    ap.add_argument("--out", type=str, default=None,
                    help="default: checkpoints/step1.pt (scale piccolo) o checkpoints/step2.pt")
    args = ap.parse_args(argv)
    if args.out is None:
        args.out = os.path.join(CKPT_DIR, "step1.pt" if args.scale == "piccolo" else "step2.pt")

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    vocab = build_tokenizer(args)
    train_data, val_data = build_datasets(args)
    print(f"train={len(train_data)} val={len(val_data)} vocab={len(vocab)} device={device}")

    model = FSMLLM(len(vocab), get_config(args.scale)).to(device)
    if args.qat:
        apply_qat_(model)
        print("QAT attivo: pesi Linear simulati in INT8 (STE)")
    n_params = sum(p.numel() for p in model.parameters())
    print(f"scale={args.scale} tokenizer={args.tokenizer} qat={args.qat} | parametri: {n_params:,}")

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.epochs, 1))

    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    best_val = float("inf")
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(
            len(train_data), generator=torch.Generator().manual_seed(args.seed + epoch)
        )
        running, n_batches = 0.0, 0
        for i in range(0, len(train_data), args.batch):
            examples = [train_data[j] for j in order[i : i + args.batch].tolist()]
            batch = _to_device(collate(examples, vocab, k=args.k), device)
            opt.zero_grad(set_to_none=True)
            loss, _ = model.forward_train(batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            running += loss.item()
            n_batches += 1
        sched.step()

        val_loss = evaluate_loss(model, val_data, vocab, args, device)
        print(
            f"epoch {epoch:3d} | train {running / max(n_batches, 1):.4f} | "
            f"val {val_loss:.4f} | {time.time() - t0:.0f}s",
            flush=True,
        )
        if val_loss < best_val:
            best_val = val_loss
            torch.save(
                {"model": model.state_dict(), "args": vars(args), "epoch": epoch, "val_loss": val_loss},
                args.out,
            )
    print(f"best val loss {best_val:.4f} -> {args.out}")


if __name__ == "__main__":
    main()