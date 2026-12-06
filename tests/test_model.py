"""Smoke test del modello su CPU: forward/backward, pesi tied e inferenza."""

import torch

from fsm_llm import data
from fsm_llm.model import FSMLLM
from fsm_llm.vocab import Vocab


def _batch(n=4, k=data.K_TRAIN, seed=11):
    vocab = Vocab()
    dataset = data.generate_dataset(n, seed=seed)
    return data.collate(dataset, vocab, k=k)


def test_pesi_condivisi_input_output():
    model = FSMLLM(len(Vocab()))
    # SPEC §3.1: la testa di output condivide i pesi dell'embedding d'input
    assert model.out_head.weight is model.encoder.emb.weight


def test_numero_parametri_dell_ordine():
    model = FSMLLM(len(Vocab()))
    n = sum(p.numel() for p in model.parameters())
    # ~0.9M: ordine di grandezza del prototipo (target SPEC ~7.5M allo Step 4)
    assert 800_000 < n < 1_200_000


def test_forward_train_perdite_finite_e_gradiente():
    torch.manual_seed(0)
    model = FSMLLM(len(Vocab()))
    batch = _batch()
    loss, comps = model.forward_train(batch)
    assert torch.isfinite(loss)
    assert set(comps) == {"ce", "phase", "conf"}
    loss.backward()
    # il gradiente raggiunge il nucleo tied e gli adapter di dominio
    assert model.core.ctx_head.weight.grad is not None
    assert model.adapters.A.grad is not None
    assert model.encoder.emb.weight.grad is not None


def test_generate_rispetta_il_budget_e_l_early_exit():
    torch.manual_seed(0)
    model = FSMLLM(len(Vocab()))
    batch = _batch(n=4)
    out = model.generate(batch, k=3, tau=0.5)
    assert out["t_used"].shape == (4,)
    assert bool((out["t_used"] >= 1).all()) and bool((out["t_used"] <= 3).all())
    assert len(out["gen"]) >= 1
    # soglia inaccessibile: nessuno haltà, tutti usano i k passi disponibili
    out2 = model.generate(batch, k=3, tau=1e9)
    assert bool((out2["t_used"] == 3).all())
    assert not out2["halted"].any()