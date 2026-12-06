"""Teacher per la distillazione (SPEC §5 Fase B).

Transformer seq2seq vanilla (encoder + decoder con cross-attention), senza registro
di stato né quantizzazione: serve a produrre distribuzioni di logits più
affidabili di quelle del modello compatto (target di L_KL) e a fornire una
traccia di "stato compresso" — pooling medio della memoria dell'encoder — usata
come target di L_state.

Due preset (``TeacherConfig``, in testa al file come da convenzione):
  * ``base``  — teacher dello Step 1 (~5M parametri, d=256, 4+2 layer);
  * ``forte`` — teacher dello Step 2 (~14M parametri, d=384, 6+3 layer): più
    potente, così la distillazione ha un vantaggio reale sul baseline.

L'allineamento con lo studente è diretto: la posizione i dei logits del teacher
predice la risposta in posizione i, come nel decoder FSM (prefisso appreso incluso).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from .vocab import PAD_ID


@dataclass(frozen=True)
class TeacherConfig:
    d_model: int
    n_heads: int
    n_enc: int
    n_dec: int
    d_ff: int
    max_dec_pos: int = 16

    @staticmethod
    def base() -> "TeacherConfig":
        """Teacher Step 1: ~5M parametri."""
        return TeacherConfig(d_model=256, n_heads=8, n_enc=4, n_dec=2, d_ff=1024)

    @staticmethod
    def forte() -> "TeacherConfig":
        """Teacher Step 2: ~14M parametri."""
        return TeacherConfig(d_model=384, n_heads=8, n_enc=6, n_dec=3, d_ff=1024)


TEACHER_SCALES = {"base": TeacherConfig.base, "forte": TeacherConfig.forte}


def get_teacher_config(name: str) -> TeacherConfig:
    try:
        return TEACHER_SCALES[name]()
    except KeyError:
        raise ValueError(
            f"scale teacher sconosciuta '{name}' (disponibili: {sorted(TEACHER_SCALES)})"
        ) from None


class TeacherTransformer(nn.Module):
    def __init__(self, vocab_size: int, cfg: TeacherConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or TeacherConfig.base()
        c = self.cfg
        self.emb = nn.Embedding(vocab_size, c.d_model, padding_idx=PAD_ID)
        enc_layer = nn.TransformerEncoderLayer(
            c.d_model, c.n_heads, c.d_ff, dropout=0.0, batch_first=True,
            norm_first=True, activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(enc_layer, c.n_enc, enable_nested_tensor=False)
        dec_layer = nn.TransformerDecoderLayer(
            c.d_model, c.n_heads, c.d_ff, dropout=0.0, batch_first=True,
            norm_first=True, activation="gelu",
        )
        self.decoder = nn.TransformerDecoder(dec_layer, c.n_dec)
        self.pos = nn.Embedding(c.max_dec_pos, c.d_model)
        # prefisso appreso: prende il posto del prefix derivato dallo stato FSM
        # nel decoder studente, così le posizioni dei logits sono allineate 1:1
        self.pref = nn.Parameter(torch.zeros(c.d_model))
        self.head = nn.Linear(c.d_model, vocab_size)
        self.head.weight = self.emb.weight  # pesi condivisi input/output

    def forward(self, enc: torch.Tensor, mask: torch.Tensor, ans: torch.Tensor,
                return_hidden: bool = False):
        """Logits (B, L, V): la posizione i predice ans[:, i], con teacher forcing su ans.

        Con ``return_hidden=True`` restituisce anche la traccia di stato compresso
        h (B, d): pooling medio (su posizioni valide) della memoria dell'encoder —
        target di L_state nella distillazione (SPEC §5 Fase B).
        """
        mem = self.encoder(self.emb(enc), src_key_padding_mask=~mask)
        b, width = ans.size()
        tok = self.emb(ans[:, :-1]) + self.pos(
            torch.arange(1, width, device=ans.device)
        ).unsqueeze(0)
        dec_in = torch.cat([self.pref.expand(b, 1, -1), tok], dim=1)
        causal = torch.triu(
            torch.ones(width, width, device=ans.device, dtype=torch.bool), diagonal=1
        )
        out = self.decoder(dec_in, mem, tgt_mask=causal, memory_key_padding_mask=~mask)
        logits = self.head(out)
        if return_hidden:
            m = mask.unsqueeze(-1).to(mem.dtype)
            h = (mem * m).sum(1) / m.sum(1).clamp_min(1.0)
            return logits, h
        return logits