"""Quantization-aware training (QAT) ed export INT8 (SPEC §5 Fase C, §3.1).

Due meccanismi:

* **QAT in training** — ``apply_qat_`` sostituisce ogni ``nn.Linear`` con un
  ``FakeQuantLinear`` che simula la quantizzazione INT8 dei pesi
  (simmetrica per-canale-uscita, round con Straight-Through Estimator): il
  forward usa i pesi quantizzati, il backward scorre come se fossero fp32.
  Le chiavi dello state_dict restano identiche a ``nn.Linear``, quindi i
  checkpoint sono compatibili con e senza QAT. Va invocato *prima* di creare
  l'optimizer. La testa di output è un ``nn.Linear`` tied all'embedding, quindi
  è coperta; embedding e GRU non sono simulati in training ma vengono
  quantizzati in export (PTQ per essi, errore misurato in ``export_int8.py``).

* **Export INT8** — ``quantize_state_int8`` converte in ``torch.int8`` tutti i
  pesi matriciali (Linear, Embedding e GRU), salvando una scala float per
  canale-uscita; ``dequantize_state_int8`` ricostruisce lo state_dict fp32 per
  il caricamento standard. Adapter LoRA, bias e layer-norm restano fp32
  (pochi KB). Un modello da ~8M di parametri passa da ~32MB (fp32) a ~8.2MB su
  disco (target SPEC: < 10MB).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

W_INT8_SUFFIX = ".w_int8"
SCALE_SUFFIX = ".scale"


class FakeQuantLinear(nn.Module):
    """Sostituto di ``nn.Linear`` con simulazione INT8 dei pesi (STE).

    Condivide i parametri con il modulo originale (niente clone): il weight
    tying tra embedding e testa di output (SPEC §3.1) resta integro.
    """

    def __init__(self, linear: nn.Linear) -> None:
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.weight = linear.weight  # parametro condiviso (tying preservato)
        self.bias = linear.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight
        scale = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / 127.0
        w_q = torch.round(w / scale).clamp(-127.0, 127.0) * scale
        w_eff = w + (w_q - w).detach()  # forward quantizzato, backward identico (STE)
        return F.linear(x, w_eff, self.bias)


def apply_qat_(model: nn.Module) -> nn.Module:
    """Sostituisce ricorsivamente ogni ``nn.Linear`` con ``FakeQuantLinear`` (in place)."""
    for name, child in list(model.named_children()):
        if isinstance(child, nn.Linear):
            setattr(model, name, FakeQuantLinear(child))
        else:
            apply_qat_(child)
    return model


def _is_matrix_weight(key: str) -> bool:
    """True se la chiave identifica un peso matriciale quantizzabile.

    Copre ``nn.Linear``/``nn.Embedding`` (``*.weight`` / ``*_weight``, incluso
    ``in_proj_weight`` dell'attention) e i pesi del GRU
    (``weight_ih_l{N}[_reverse]``, ``weight_hh_l{N}[_reverse]``): la tabella
    della SPEC vuole l'encoder INT8 anche in export.
    """
    if key.endswith(".weight") or key.endswith("_weight"):
        return True
    return ".weight_ih_l" in key or ".weight_hh_l" in key


def _is_quantizable(model: nn.Module, key: str) -> bool:
    """Un parametro è quantizzabile se è un peso matriciale (Linear/Embedding/GRU)."""
    if not _is_matrix_weight(key):
        return False
    try:
        p = model.get_parameter(key)
    except (AttributeError, KeyError):
        return False
    return p.dim() >= 2


def quantize_state_int8(model: nn.Module) -> dict:
    """Converte i pesi matriciali in INT8 simmetrico per-canale-uscita.

    Restituisce una mappa state_dict-like: ogni peso quantizzato appare come
    ``<nome>.w_int8`` (torch.int8) più ``<nome>.scale`` (float32, forma
    ``(out_features,)``); tutti gli altri tensori (bias, buffer, parametri
    1-D, adapter) restano fp32 con il nome originale.
    """
    sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    for k in list(sd.keys()):
        if _is_quantizable(model, k):
            w = sd[k]
            scale = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / 127.0
            sd[k + W_INT8_SUFFIX] = torch.round(w / scale).clamp(-127.0, 127.0).to(torch.int8)
            sd[k + SCALE_SUFFIX] = scale.squeeze(1)
            del sd[k]
    return sd


def dequantize_state_int8(qsd: dict) -> dict:
    """Ricostruisce lo state_dict fp32 dai tensori int8 + scale (per ``load_state_dict``)."""
    sd: dict = {}
    for k, v in qsd.items():
        if isinstance(v, torch.Tensor) and v.dtype == torch.int8:
            name = k[: -len(W_INT8_SUFFIX)]
            sd[name] = v.float() * qsd[name + SCALE_SUFFIX].unsqueeze(1)
        elif k.endswith(SCALE_SUFFIX):
            continue  # già consumata dalla voce .w_int8 corrispondente
        else:
            sd[k] = v
    return sd