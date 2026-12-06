"""Valutazione Step 1 (SPEC §6): accuratezza vs step budget K, early exit, routing, per-dominio."""

from __future__ import annotations

import argparse
import json
import os
import time

import torch

from .data import collate, load_or_generate
from .model import FSMLLM
from .vocab import Vocab

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(_ROOT, "data")
CKPT_DIR = os.path.join(_ROOT, "checkpoints")


def _to_device(batch: dict, device: str) -> dict:
    return {k: v.to(device) for k, v in batch.items() if torch.is_tensor(v)}


def main(argv=None):
    ap = argparse.ArgumentParser(description="FSM-LLM — valutazione Step 1")
    ap.add_argument("--ckpt", type=str, default=os.path.join(CKPT_DIR, "step1.pt"))
    ap.add_argument("--test-n", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--tau", type=float, default=0.5)
    ap.add_argument("--ks", type=int, nargs="*", default=[1, 2, 4, 8, 16])
    ap.add_argument("--out", type=str, default=os.path.join(CKPT_DIR, "step1_results.json"))
    args = ap.parse_args(argv)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    vocab = Vocab()
    model = FSMLLM(len(vocab)).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    test = load_or_generate(
        args.test_n, args.seed + 2,
        os.path.join(DATA_DIR, f"test_n{args.test_n}_s{args.seed + 2}.json"),
    )
    n_params = sum(p.numel() for p in model.parameters())
    results = {
        "checkpoint": args.ckpt,
        "epoch": ckpt.get("epoch"),
        "val_loss": ckpt.get("val_loss"),
        "params": n_params,
        "size_int8_MB": round(n_params / 1e6, 2),
        "tau": args.tau,
        "K": {},
    }

    for K in args.ks:
        correct = 0
        per_dom = [0, 0]
        dom_tot = [0, 0]
        t_sum, early3, halted_cnt, route_ok = 0, 0, 0, 0
        t0 = time.time()
        with torch.no_grad():
            for i in range(0, len(test), args.batch):
                examples = test[i : i + args.batch]
                batch = _to_device(collate(examples, vocab, k=1), device)
                out = model.generate(batch, k=K, tau=args.tau)
                gen = torch.stack(out["gen"], dim=1)  # (B, max_new)
                t_used = out["t_used"].tolist()
                halted = out["halted"].tolist()
                route = out["route"].argmax(dim=-1).tolist()
                for b, ex in enumerate(examples):
                    text = ""
                    for tok in gen[b].tolist():
                        if tok == vocab.eos:
                            break
                        text += vocab.id2tok[tok]
                    ok = int(text == ex["answer"])
                    correct += ok
                    d = ex["domain"]
                    dom_tot[d] += 1
                    per_dom[d] += ok
                    t_sum += t_used[b]
                    early3 += int(t_used[b] <= 3)
                    halted_cnt += int(bool(halted[b]))
                    route_ok += int(route[b] == d)
        n = len(test)
        elapsed = time.time() - t0
        entry = {
            "accuracy": round(correct / n, 4),
            "acc_logica": round(per_dom[0] / max(dom_tot[0], 1), 4),
            "acc_aritmetica": round(per_dom[1] / max(dom_tot[1], 1), 4),
            "avg_T": round(t_sum / n, 2),
            "halt_rate": round(halted_cnt / n, 4),
            "early_exit_T_le_3": round(early3 / n, 4),
            "routing_acc": round(route_ok / n, 4),
            "seconds": round(elapsed, 1),
        }
        results["K"][str(K)] = entry
        print(
            f"K={K:2d} | acc {entry['accuracy']:.3f} "
            f"(logica {entry['acc_logica']:.3f} / aritmetica {entry['acc_aritmetica']:.3f}) | "
            f"T medio {entry['avg_T']:.2f} | early(T<=3) {entry['early_exit_T_le_3']:.3f} | "
            f"routing {entry['routing_acc']:.3f} | halt {entry['halt_rate']:.3f} | {elapsed:.0f}s",
            flush=True,
        )

    if os.path.dirname(args.out):
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, ensure_ascii=False)
    print(f"parametri: {n_params:,} (~{n_params / 1e6:.2f}M — ~{n_params / 1e6:.1f} MB in INT8)")
    print(f"risultati -> {args.out}")


if __name__ == "__main__":
    main()