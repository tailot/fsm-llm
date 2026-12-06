"""QAT: fake-quant in training (STE) ed export INT8 (tying e chiavi preservati)."""

import torch

from fsm_llm import data
from fsm_llm.model import FSMLLM
from fsm_llm.qat import FakeQuantLinear, apply_qat_, dequantize_state_int8, quantize_state_int8
from fsm_llm.vocab import Vocab


def test_apply_qat_condivide_pesi_e_tying():
    model = FSMLLM(len(Vocab()))
    apply_qat_(model)
    # SPEC §3.1: il weight tying embedding ↔ testa di output resta integro
    assert model.out_head.weight is model.encoder.emb.weight
    # ogni nn.Linear è stato sostituito, ma le chiavi dello state_dict non cambiano
    assert any(isinstance(m, FakeQuantLinear) for m in model.modules())
    assert "encoder.emb.weight" in model.state_dict()


def test_qat_forward_backward():
    torch.manual_seed(0)
    model = FSMLLM(len(Vocab()))
    apply_qat_(model)
    vocab = Vocab()
    batch = data.collate(data.generate_dataset(4, seed=3), vocab, k=data.K_TRAIN)
    loss, comps = model.forward_train(batch)
    assert torch.isfinite(loss)
    loss.backward()
    # lo STE fa arrivare il gradiente al peso originale (condiviso)
    assert model.encoder.emb.weight.grad is not None


def test_quantize_dequantize_roundtrip():
    torch.manual_seed(0)
    model = FSMLLM(len(Vocab()))
    qsd = quantize_state_int8(model)
    assert any(v.dtype == torch.int8 for v in qsd.values())
    # linear/embedding/GRU quantizzati, adapter LoRA e bias no
    assert "encoder.emb.weight.w_int8" in qsd
    assert "encoder.gru.weight_ih_l0.w_int8" in qsd
    assert "encoder.gru.weight_hh_l0_reverse.w_int8" in qsd
    assert "adapters.A.w_int8" not in qsd
    assert "encoder.gru.bias_ih_l0.w_int8" not in qsd
    sd = dequantize_state_int8(qsd)
    # le chiavi ricostruite devono caricare in un modello identico (strict=True)
    model2 = FSMLLM(len(Vocab()))
    model2.load_state_dict(sd)
    # errore per elemento ≤ scala/2 (quantizzazione simmetrica per-canale-uscita)
    msd = model.state_dict()
    n_quantized = 0
    for k in qsd:
        if k.endswith(".w_int8"):
            n_quantized += 1
            name = k[: -len(".w_int8")]
            scale = qsd[name + ".scale"]
            assert (sd[name] - msd[name]).abs().max().item() <= scale.max().item() * 0.5 + 1e-6
    assert n_quantized >= 5  # tutti i Linear del piccolo + embedding tied


def test_qat_non_cambia_le_chiavi_dello_state_dict():
    # compatibilità dei checkpoint: con e senza QAT le chiavi coincidono
    torch.manual_seed(0)
    m1 = FSMLLM(len(Vocab()))
    torch.manual_seed(0)
    m2 = FSMLLM(len(Vocab()))
    apply_qat_(m2)
    assert set(m1.state_dict().keys()) == set(m2.state_dict().keys())
    # il tying è preservato: la testa condivide il peso dell'embedding
    assert m2.out_head.weight is m2.encoder.emb.weight
    # e la quantizzazione funziona anche su un modello con QAT attivo
    qsd = quantize_state_int8(m2)
    m2.load_state_dict(dequantize_state_int8(qsd))