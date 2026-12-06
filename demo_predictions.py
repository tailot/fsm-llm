"""Demo: mostra alcune previsioni del modello FSM-LLM addestrato, per dominio.

Scala e tokenizer di default sono letti dagli args del checkpoint (come evaluate.py),
quindi funziona sia con il checkpoint Step 1 (piccolo/caratteri) sia con Step 2
(step2/bpe, anche distillato o INT8).

Uso:
    python demo_predictions.py [--ckpt checkpoints/step2.pt] [--n 4] [--k 8]
"""
import argparse
import os

import torch

from fsm_llm import data
from fsm_llm.bpe import BPETokenizer
from fsm_llm.model import SCALES, FSMLLM, get_config
from fsm_llm.vocab import Vocab

_ROOT = os.path.dirname(os.path.abspath(__file__))
BPE_PATH = os.path.join(_ROOT, "assets", "bpe256.json")


def main():
    ap = argparse.ArgumentParser(description="Demo previsioni FSM-LLM")
    ap.add_argument("--ckpt", default=os.path.join(_ROOT, "checkpoints", "step2.pt"))
    ap.add_argument("--n", type=int, default=4, help="esempi per dominio")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--seed", type=int, default=99)
    ap.add_argument("--scale", choices=sorted(SCALES), default=None)
    ap.add_argument("--tokenizer", choices=["caratteri", "bpe"], default=None)
    ap.add_argument("--bpe-path", type=str, default=None)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    ck_args = ck.get("args") or {}
    scale = args.scale or ck_args.get("scale", "piccolo")
    tokenizer = args.tokenizer or ck_args.get("tokenizer", "caratteri")
    bpe_path = args.bpe_path or ck_args.get("bpe_path", BPE_PATH)

    vocab = BPETokenizer.load(bpe_path) if tokenizer == "bpe" else Vocab()
    model = FSMLLM(len(vocab), get_config(scale)).to(device)
    model.load_state_dict(ck["model"])
    model.eval()

    n_d = len(data.DOMAINS)
    examples = data.load_or_generate(n_d * args.n, args.seed, data.cache_path("demo", n_d * args.n, args.seed))
    by_dom = {d: [e for e in examples if e["domain"] == d][: args.n] for d in range(n_d)}

    for d in range(n_d):
        print(f"\n=== {data.DOMAINS[d]} ===")
        if not by_dom[d]:
            print("(nessun esempio nel campione)")
            continue
        batch = {k: v.to(device) for k, v in data.collate(by_dom[d], vocab, k=args.k).items() if torch.is_tensor(v)}
        out = model.generate(batch, k=args.k, max_new=6)
        gen = torch.stack(out["gen"], dim=1)  # (B, max_new)
        for i, ex in enumerate(by_dom[d]):
            text = ""
            for tok in gen[i].tolist():
                if tok == vocab.eos:
                    break
                text += vocab.id2tok[tok]
            mark = "OK " if text == ex["answer"] else "ERR"
            t_used = int(out["t_used"][i])
            halted = "si" if bool(out["halted"][i]) else "no"
            print(f"  {ex['input']:<44} atteso={ex['answer']:<6} pred={text:<6} {mark} (T={t_used}, halt={halted})")


if __name__ == "__main__":
    main()