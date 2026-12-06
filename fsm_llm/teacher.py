"""Teacher per la distillazione ridotta (Binario 2, SPEC §5 Fase B).

Transformer seq2seq vanilla (encoder + decoder con cross-attention), senza registro
di stato né quantizzazione: serve solo a produrre distribuzioni di logits più
affidabili di quelle del modello compatto, usate come target di L_KL.

L'allineamento con lo studente è diretto: la posizione i dei logits del teacher
predice la risposta in posizione i, come nel decoder FSM (prefisso appreso incluso).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .vocab import PAD_ID

D_TEACHER = 256
N_HEADS_T = 8
N_ENC_T = 4
N_DEC_T = 2
D_FF_T = 1024
MAX_DEC_POS_T = 16


class TeacherTransformer(nn.Module):
    def __init__(self, vocab_size: int) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, D_TEACHER, padding_idx=PAD_ID)
        enc_layer = nn.TransformerEncoderLayer(
            D_TEACHER, N_HEADS_T, D_FF_T, dropout=0.0, batch_first=True,
            norm_first=True, activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(enc_layer, N_ENC_T, enable_nested_tensor=False)
        dec_layer = nn.TransformerDecoderLayer(
            D_TEACHER, N_HEADS_T, D_FF_T, dropout=0.0, batch_first=True,
            norm_first=True, activation="gelu",
        )
        self.decoder = nn.TransformerDecoder(dec_layer, N_DEC_T)
        self.pos = nn.Embedding(MAX_DEC_POS_T, D_TEACHER)
        # prefisso appreso: prende il posto del prefix derivato dallo stato FSM
        # nel decoder studente, così le posizioni dei logits sono allineate 1:1
        self.pref = nn.Parameter(torch.zeros(D_TEACHER))
        self.head = nn.Linear(D_TEACHER, vocab_size)
        self.head.weight = self.emb.weight  # pesi condivisi input/output

    def forward(self, enc: torch.Tensor, mask: torch.Tensor, ans: torch.Tensor) -> torch.Tensor:
        """Logits (B, L, V): la posizione i predice ans[:, i], con teacher forcing su ans."""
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
        return self.head(out)