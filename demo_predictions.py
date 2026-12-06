"""Demo: mostra alcune previsioni del modello FSM-LLM addestrato (Step 1).

Uso:
    python demo_predictions.py [--ckpt checkpoints/step1.pt] [--n 6] [--k 8]
"""
import argparse

import torch

from fsm_llm import vocab as V
from fsm_llm.data import collate, load_or_generate
from fsm_llm.model import FSMLLM
from fsm_llm.train import _cache_path, _to_device


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/step1.pt")
    ap.add_argument("--n", type=int, default=6, help="esempi per dominio")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--seed", type=int, default=99)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    v = V.Vocab()
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    model = FSMLLM(len(v)).to(device)
    model.load_state_dict(ck["model"])
    model.eval()

    ex = load_or_generate(2 * args.n, args.seed, _cache_path("demo", 2 * args.n, args.seed))
    logic = [e for e in ex if e["domain"] == 0][: args.n]
    arith = [e for e in ex if e["domain"] == 1][: args.n]

    batch = _to_device(collate(logic + arith, v, k=args.k), device)
    out = model.generate(batch, k=args.k)
    gen = out["gen"]  # lista di (B,) long tensor: un entry per passo di decodifica

    for i, ex_i in enumerate(logic + arith):
        dom = "LOGICA    " if ex_i["domain"] == 0 else "ARITMETICA"
        pred = v.decode([g[i].item() for g in gen]).replace("<EOS>", "").strip()
        mark = "OK " if pred == ex_i["answer"] else "ERR"
        print(f"[{dom}] {ex_i['input']:<42} atteso={ex_i['answer']:<3} pred={pred:<3} {mark}")


if __name__ == "__main__":
    main()