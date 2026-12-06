"""Registry di stato esplicito e quantizzazione (SPEC §2.1, §5 Fase C)."""

import torch


def fake_quantize_int8(x: torch.Tensor) -> torch.Tensor:
    """Quantizzazione finta INT8 simmetrica per-esempio con Straight-Through Estimator.

    Forward: valori arrotondati su 256 livelli e ri-dequantizzati;
    backward: gradiente identità (STE), come da SPEC §5 Fase C.
    """
    scale = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6) / 127.0
    xq = torch.round(x / scale).clamp(-127.0, 127.0) * scale
    return x + (xq - x).detach()


def coherence_project(ctx: torch.Tensor, target_norm: torch.Tensor) -> torch.Tensor:
    """Controllo di coerenza su R_contesto (SPEC §4, passo 3):
    renormalizzazione soft verso la norma media in movimento, così che lo
    scratchpad quantizzato resti su una scala stabile e deterministica.
    """
    norm = ctx.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    factor = (target_norm / norm).clamp(0.75, 1.25)
    return ctx * factor