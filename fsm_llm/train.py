"""Training dello Step 1 (SPEC §7): nucleo theta, adapter phi_d e decodificatore g_psi.

Loss composita semplificata (SPEC §5.B): CE sull'output + CE sulla schedule delle
fasi + BCE sulla confidenza (halt). L_beta (stati vs teacher) e L_KL richiedono le
tracce del teacher e arrivano con lo Step 2 (distillazione); L_ponder è proxy-diffatta
e viene misurata a valutazione (tasso di early exit).
"""

from __future__ import annotations

import argparse
import os
import random
import time

import torch

from .data import K_TRAIN, collate, load_or_generate
from .model import FSMLLM
from .vocab import Vocab

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(_ROOT, "data")
CKPT_DIR = os.path.join(_ROOT, "checkpoints")


def _cache_path(name: str, n: int, seed: int) -> str:
    return os.path.join(DATA_DIR, f"{name}_n{n}_s{seed}.json")


def build_datasets(args):
    train = load_or_generate(args.train_n, args.seed, _cache_path("train", args.train_n, args.seed))
    val = load_or_generate(args.val_n, args.seed + 1, _cache_path("val", args.val_n, args.seed + 1))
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
    ap = argparse.ArgumentParser(description="FSM-LLM — training Step 1")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--train-n", type=int, default=12000)
    ap.add_argument("--val-n", type=int, default=1500)
    ap.add_argument("--k", type=int, default=K_TRAIN)
    ap.add_argument("--out", type=str, default=os.path.join(CKPT_DIR, "step1.pt"))
    args = ap.parse_args(argv)

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    vocab = Vocab()
    train_data, val_data = build_datasets(args)
    print(f"train={len(train_data)} val={len(val_data)} vocab={len(vocab)} device={device}")

    model = FSMLLM(len(vocab)).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"parametri: {n_params:,}")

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