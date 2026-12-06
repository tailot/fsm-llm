"""Invarianti del generatore dati e del collate (SPEC §4)."""

import re

import torch

from fsm_llm import data
from fsm_llm.vocab import Vocab


def test_phase_schedule_lunghezza_e_bordi():
    # Schedule canonica: PARSE + DECOMPOSE + (T*-1) VERIFY + SYNTHESIZE;
    # per T_star <= 0 si riduce a PARSE + SYNTHESIZE.
    for t in range(0, 7):
        sched = data.phase_schedule(t)
        assert len(sched) == (2 if t <= 0 else t + 2)
        assert sched[0] == data.PH_PARSE
        assert sched[-1] == data.PH_SYNTHESIZE
        if t >= 1:
            assert sched[1] == data.PH_DECOMPOSE
        if t >= 2:
            assert all(ph == data.PH_VERIFY for ph in sched[2:-1])


def test_determinismo_del_generatore():
    a = data.generate_dataset(100, seed=5)
    b = data.generate_dataset(100, seed=5)
    assert a == b


def test_domini_bilanciati():
    dataset = data.generate_dataset(200, seed=6)
    for d in range(len(data.DOMAINS)):
        assert sum(ex["domain"] == d for ex in dataset) == 200 // len(data.DOMAINS)


def test_budget_passi_entro_k_train():
    # Invariante critico: T_star + 2 <= K_TRAIN; altrimenti la schedule
    # verrebbe troncata dal collate e il training vedrebbe target incompleti.
    dataset = data.generate_dataset(2000, seed=7)
    assert max(ex["T_star"] for ex in dataset) + 2 <= data.K_TRAIN


def test_risposte_valide():
    dataset = data.generate_dataset(800, seed=8)
    for ex in dataset:
        d = ex["domain"]
        if d in (0, 1):  # logica e logica profonda: valore di verità
            assert ex["answer"] in ("0", "1")
        elif d == 2:
            # il resto mod m deve stare in [0, m)
            m = int(ex["input"].rsplit("%", 1)[1].strip())
            assert 0 <= int(ex["answer"]) < m
        else:
            # aritmetica con riporto: ricalcola l'espressione (solo cifre, + e -)
            tokens = re.findall(r"\d+|[-+]", ex["input"])
            value = int(tokens[0])
            i = 1
            while i < len(tokens):
                value = value + int(tokens[i + 1]) if tokens[i] == "+" else value - int(tokens[i + 1])
                i += 2
            assert int(ex["answer"]) == value and value >= 0


def test_collate_shapes_e_target():
    vocab = Vocab()
    dataset = data.generate_dataset(16, seed=9)
    k = data.K_TRAIN
    batch = data.collate(dataset, vocab, k=k)
    b = len(dataset)
    assert batch["enc"].shape[0] == b
    assert batch["mask"].dtype == torch.bool
    assert batch["ans"].shape[0] == b
    assert batch["S"].shape == (b,)
    assert batch["phase_tgt"].shape == (b, k)
    assert batch["conf_tgt"].shape == (b, k)
    assert batch["domain"].shape == (b,)
    # lunghezze di schedule coerenti con S
    for i, ex in enumerate(dataset):
        assert int(batch["S"][i]) == len(data.phase_schedule(ex["T_star"]))
    # ogni riga inizia con PARSE (nessun troncamento con k = K_TRAIN)
    assert (batch["phase_tgt"][:, 0] == data.PH_PARSE).all()
    # confidenza target: 1 dal passo S-1 in poi (halt progressivo)
    for i in range(b):
        s = int(batch["S"][i])
        assert batch["conf_tgt"][i, s - 1] == 1.0
        if s >= 2:
            assert batch["conf_tgt"][i, s - 2] == 0.0