"""Smoke test del teacher e delle loss di distillazione (SPEC §5 Fase B)."""

import torch

from fsm_llm import data
from fsm_llm.distill import kl_distill, ponder_cost
from fsm_llm.model import FSMLLM
from fsm_llm.teacher import TeacherTransformer
from fsm_llm.vocab import PAD_ID, Vocab


def _batch(n=4, seed=11):
    vocab = Vocab()
    return data.collate(data.generate_dataset(n, seed=seed), vocab, k=data.K_TRAIN)


def test_teacher_forme_e_pesi_tied():
    torch.manual_seed(0)
    vocab = Vocab()
    teacher = TeacherTransformer(len(vocab))
    assert teacher.head.weight is teacher.emb.weight
    batch = _batch()
    logits = teacher(batch["enc"], batch["mask"], batch["ans"])
    assert logits.shape == (batch["ans"].size(0), batch["ans"].size(1), len(vocab))
    assert torch.isfinite(logits).all()


def test_forward_train_return_logits():
    # return_logits espande la firma senza romperla (compatibilità con train.py).
    # Il buffer target_norm è una EMA aggiornata a ogni forward in training:
    # lo si ripristina tra le due chiamate per un confronto deterministico.
    torch.manual_seed(0)
    vocab = Vocab()
    model = FSMLLM(len(vocab))
    batch = _batch()
    model.core.target_norm.fill_(8.0)
    loss, comps, logits = model.forward_train(batch, return_logits=True)
    model.core.target_norm.fill_(8.0)
    loss2, comps2 = model.forward_train(batch)
    assert logits.shape == (batch["ans"].size(0), batch["ans"].size(1), len(vocab))
    assert torch.allclose(loss, loss2)


def test_kl_distill_allineamento_e_mask():
    torch.manual_seed(0)
    vocab = Vocab()
    b = 3
    ans = torch.randint(0, len(vocab), (b, 4))
    ans[0, 3] = PAD_ID  # una posizione di pad va esclusa dalla KL
    logits_s = torch.randn(b, 4, len(vocab), requires_grad=True)
    logits_t = torch.randn(b, 4, len(vocab))
    mask = ans != PAD_ID
    kl = kl_distill(logits_s, logits_t, mask)
    assert torch.isfinite(kl) and kl.item() >= -1e-6
    # KL nulla quando le distribuzioni coincidono
    zero = kl_distill(logits_t, logits_t, mask)
    assert torch.allclose(zero, torch.zeros(()), atol=1e-5)
    # il gradiente scorre dallo studente
    kl.backward()
    assert logits_s.grad is not None


def test_kl_distill_temperatura():
    # con T > 1 (Hinton) la KL resta nulla a distribuzioni coincidenti e positiva
    # altrimenti; lo scaling T² non deve cambiare il punto di minimo
    torch.manual_seed(0)
    b, T = 3, 2.0
    logits = torch.randn(b, 4, 33)
    mask = torch.ones(b, 4, dtype=torch.bool)
    zero = kl_distill(logits, logits, mask, temperature=T)
    assert torch.allclose(zero, torch.zeros(()), atol=1e-5)
    student = torch.randn(b, 4, 33, requires_grad=True)
    kl = kl_distill(student, logits, mask, temperature=T)
    assert kl.item() > 0
    kl.backward()
    assert student.grad is not None


def test_ponder_cost_range_e_monotonia():
    # surrogate di E[T]/K: confidenza molto negativa (mai halt) -> ~1;
    # confidenza molto positiva (halt immediato) -> ~1/k
    k = 8
    low = ponder_cost(torch.full((2, k), -10.0))
    high = ponder_cost(torch.full((2, k), 10.0))
    assert 0.9 < low.item() <= 1.0 + 1e-6
    assert high.item() < 0.2
    assert low.item() > high.item()


def test_teacher_return_hidden():
    # L_state usa la traccia di stato compresso del teacher (pooling della memoria)
    torch.manual_seed(0)
    vocab = Vocab()
    teacher = TeacherTransformer(len(vocab))
    batch = _batch()
    logits, h = teacher(batch["enc"], batch["mask"], batch["ans"], return_hidden=True)
    assert h.shape == (batch["enc"].size(0), teacher.cfg.d_model)
    assert torch.isfinite(h).all() and torch.isfinite(logits).all()