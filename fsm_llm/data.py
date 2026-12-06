"""Dataset sintetico per il prototipo Step 1: logica proposizionale e aritmetica modulare.

Ogni esempio contiene:
  * ``input``  : stringa da valutare (formula + assegnazione, oppure espressione modulare)
  * ``answer`` : output atteso (valore di verità, oppure resto in decimale)
  * ``T_star`` : numero nominale di passi di calcolo (operazioni nell'espressione)
  * ``domain`` : 0 = logica, 1 = aritmetica

La schedule canonica delle fasi (SPEC §4) è derivata da ``T_star``:
    [PARSE, DECOMPOSE, VERIFY * (T_star - 1), SYNTHESIZE]
"""

from __future__ import annotations

import json
import os
import random

import torch

DOMAINS = ("logica", "aritmetica")

# Indici di fase (SPEC §2.1)
PH_PARSE, PH_DECOMPOSE, PH_HYPOTHESIZE, PH_VERIFY, PH_SYNTHESIZE, PH_HALT = range(6)

K_TRAIN = 8  # budget di passi interni usato in training (max S = T_star + 2 <= 7)


# ---------------------------------------------------------------- logica

def _n(node) -> int:
    """Conteggio nodi interni: ultimo elemento di ogni nodo (formato uniforme)."""
    return node[-1]


def _logic_tree(rng: random.Random, budget: int, depth: int):
    """Albero proposizionale casuale; l'ultimo elemento del nodo è il conteggio dei nodi interni."""
    if budget <= 0 or depth <= 0 or rng.random() < 0.30:
        return ("var", rng.choice("pqr"), 0)
    if rng.random() < 0.25:
        child = _logic_tree(rng, budget - 1, depth - 1)
        return ("not", child, 1 + _n(child))
    op = rng.choice("&|>")
    # Il nodo binario costa 1; il budget residuo è diviso tra i due figli,
    # così il conteggio totale dei nodi interni non supera mai `budget`.
    left_budget = (budget - 1) // 2
    right_budget = budget - 1 - left_budget
    left = _logic_tree(rng, left_budget, depth - 1)
    right = _logic_tree(rng, right_budget, depth - 1)
    return ("bin", op, left, right, 1 + _n(left) + _n(right))


def _render_logic(node) -> str:
    kind = node[0]
    if kind == "var":
        return node[1]
    if kind == "not":
        return "~" + _render_logic(node[1])
    _, op, left, right, _ = node
    return "(" + _render_logic(left) + op + _render_logic(right) + ")"


def _eval_logic(node, assign) -> int:
    kind = node[0]
    if kind == "var":
        return assign[node[1]]
    if kind == "not":
        return 1 - _eval_logic(node[1], assign)
    _, op, left, right, _ = node
    a = _eval_logic(left, assign)
    b = _eval_logic(right, assign)
    if op == "&":
        return a & b
    if op == "|":
        return a | b
    return 1 if (not a) or b else 0  # implicazione >


def _gen_logic(rng: random.Random) -> dict:
    tree = _logic_tree(rng, budget=rng.randint(1, 5), depth=rng.randint(1, 3))
    assign = {v: rng.randint(0, 1) for v in "pqr"}
    formula = _render_logic(tree)
    value = _eval_logic(tree, assign)
    inp = formula + " " + " ".join(f"{v}={assign[v]}" for v in "pqr")
    return {"domain": 0, "input": inp, "answer": str(value), "T_star": _n(tree)}


# ---------------------------------------------------------------- aritmetica

def _gen_arith(rng: random.Random, max_ops: int = 5) -> dict:
    m = rng.choice([3, 5, 7, 11, 13])
    n_ops = rng.randint(1, max_ops)
    nums = [rng.randint(0, 99) for _ in range(n_ops + 1)]
    ops = [rng.choice("+-*") for _ in range(n_ops)]

    # Rendering annidato a sinistra: (((a0 + a1) * a2) + a3) % m
    # La riduzione mod m a ogni passo è equivalente alla riduzione finale per + e *.
    expr = str(nums[0])
    value = nums[0]
    for i in range(n_ops):
        expr = "(" + expr + " " + ops[i] + " " + str(nums[i + 1]) + ")"
        if ops[i] == "+":
            value = (value + nums[i + 1]) % m
        else:
            value = (value * nums[i + 1]) % m

    inp = expr + " % " + str(m)
    return {"domain": 1, "input": inp, "answer": str(value), "T_star": n_ops}


# ---------------------------------------------------------------- dataset

def make_example(rng: random.Random, domain: int) -> dict:
    return _gen_logic(rng) if domain == 0 else _gen_arith(rng)


def generate_dataset(n: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    return [make_example(rng, i % 2) for i in range(n)]  # domini bilanciati


def load_or_generate(n: int, seed: int, path: str) -> list[dict]:
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    data = generate_dataset(n, seed)
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False)
    return data


def phase_schedule(t_star: int) -> list[int]:
    """Schedule canonica delle fasi per un esempio (SPEC §4)."""
    if t_star <= 0:
        return [PH_PARSE, PH_SYNTHESIZE]
    return [PH_PARSE, PH_DECOMPOSE] + [PH_VERIFY] * (t_star - 1) + [PH_SYNTHESIZE]


# ---------------------------------------------------------------- collate

def collate(examples: list[dict], vocab, k: int = K_TRAIN) -> dict:
    """Trasforma una lista di esempi in tensori di batch (CPU)."""
    batch = len(examples)

    # Codifica input: <BOS> <marcatore dominio> caratteri <EOS>
    enc_seqs = []
    for ex in examples:
        marker = vocab.tok2id["L" if ex["domain"] == 0 else "A"]
        enc_seqs.append([vocab.bos, marker] + vocab.encode(ex["input"]) + [vocab.eos])

    length_enc = torch.tensor([len(s) for s in enc_seqs])
    width = int(length_enc.max())
    enc = torch.full((batch, width), vocab.pad, dtype=torch.long)
    mask = torch.zeros((batch, width), dtype=torch.bool)
    for b, s in enumerate(enc_seqs):
        enc[b, : len(s)] = torch.tensor(s)
        mask[b, : len(s)] = True

    # Output: caratteri della risposta + <EOS>, zero-paddati
    ans_seqs = [[vocab.tok2id[c] for c in ex["answer"]] + [vocab.eos] for ex in examples]
    width_ans = max(len(s) for s in ans_seqs)
    ans = torch.full((batch, width_ans), vocab.pad, dtype=torch.long)
    for b, s in enumerate(ans_seqs):
        ans[b, : len(s)] = torch.tensor(s)

    # Target di stato: schedule delle fasi + confidenza (halt a partire dal passo S)
    s_len = torch.tensor([len(phase_schedule(ex["T_star"])) for ex in examples])
    phase_tgt = torch.full((batch, k), PH_HALT, dtype=torch.long)
    for b, ex in enumerate(examples):
        # Tronca per k: in training non può accadere (max S = 7 <= K_TRAIN = 8);
        # in inferenza i target di stato non sono usati (collate k=1).
        sched = phase_schedule(ex["T_star"])[:k]
        phase_tgt[b, : len(sched)] = torch.tensor(sched)
    ar = torch.arange(k).unsqueeze(0)
    conf_tgt = (ar >= (s_len - 1).unsqueeze(1)).float()

    return {
        "enc": enc,
        "mask": mask,
        "ans": ans,
        "S": s_len,
        "phase_tgt": phase_tgt,
        "conf_tgt": conf_tgt,
        "domain": torch.tensor([ex["domain"] for ex in examples]),
        "answer_str": [ex["answer"] for ex in examples],
    }