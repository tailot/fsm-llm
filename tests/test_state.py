"""Quantizzazione finta e proiezione di coerenza (SPEC §5 Fase C)."""

import torch

from fsm_llm.state import coherence_project, fake_quantize_int8


def test_fake_quant_ste_gradiente_identita():
    x = torch.randn(3, 5, requires_grad=True)
    y = fake_quantize_int8(x)
    y.sum().backward()
    # STE: il backward è l'identità
    assert torch.allclose(x.grad, torch.ones_like(x))


def test_fake_quant_griglia_e_rango():
    torch.manual_seed(0)
    x = torch.randn(2, 16) * 3.0
    y = fake_quantize_int8(x)
    scale = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6) / 127.0
    # i valori quantizzati stanno sulla griglia di 256 livelli simmetrici
    assert torch.allclose(y / scale, (y / scale).round(), atol=1e-4)
    # per costruzione |y| <= 127 * scale
    assert (y.abs() <= 127.0 * scale + 1e-6).all()


def test_fake_quant_input_nullo():
    x = torch.zeros(1, 4)
    assert torch.allclose(fake_quantize_int8(x), torch.zeros(1, 4))


def test_coherence_project_clamp():
    target = torch.tensor(8.0)
    # norma molto grande: il fattore di rinormalizzazione è clampato a 0.75
    ctx = torch.full((1, 64), 100.0 / 8.0)  # norma = 100
    out = coherence_project(ctx, target)
    assert torch.allclose(out.norm(), ctx.norm() * 0.75, atol=1e-3)
    # norma molto piccola: fattore clampato a 1.25
    ctx2 = torch.full((1, 64), 0.001 / 8.0)  # norma = 0.001
    out2 = coherence_project(ctx2, target)
    assert torch.allclose(out2.norm(), ctx2.norm() * 1.25, atol=1e-6)


def test_coherence_project_invariante_a_target():
    # ctx già sulla norma target: fattore 1, valore invariato
    ctx = torch.randn(2, 64)
    ctx = ctx / ctx.norm(dim=-1, keepdim=True) * 8.0
    out = coherence_project(ctx, torch.tensor(8.0))
    assert torch.allclose(out, ctx, atol=1e-5)