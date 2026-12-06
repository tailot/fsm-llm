"""Smoke test del teacher e della loss di distillazione (Binario 2)."""

import torch

from fsm_llm import data
from fsm_llm.distill import kl_distill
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
    # return_logits espande la firma senza romperla (compatibilità con train.py)
    torch.manual_seed(0)
    vocab = Vocab()
    model = FSMLLM(len(vocab))
    batch = _batch()
    loss, comps, logits = model.forward_train(batch, return_logits=True)
    assert logits.shape == (batch["ans"].size(0), batch["ans"].size(1), len(vocab))
    loss2, comps2 = model.forward_train(batch)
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