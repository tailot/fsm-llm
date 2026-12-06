"""Modello FSM-LLM (SPEC §2-§4).

Componenti:
  * ``InputEncoder``   — E(X): GRU bidirezionale a 2 layer + attention pooling a testa singola
  * ``DomainRouter``   — R_domain: routing top-k sugli adapter di dominio
  * ``DomainAdapters`` — phi_d: adapter in stile LoRA rank-4 su R_contesto (innestabili a caldo)
  * ``TransitionCore`` — f_theta: pesi condivisi tra i passi t = 1..K (weight tying temporale)
  * ``FSMLLM``         — ciclo di transizione multipasso + decodificatore leggero g_psi
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .state import coherence_project, fake_quantize_int8
from .vocab import EOS_ID, PAD_ID

# Dimensioni del prototipo: volutamente più piccole del target SPEC §3.1
# (~7.5M parametri per il modello completo; qui ~1M per addestramento rapido su CPU).
D_MODEL = 128
D_STATE = 64
N_HEADS = 4
D_FF = 256
N_CORE_LAYERS = 2
N_DEC_LAYERS = 2
N_PHASES = 6
N_DOMAINS = 2
ADAPTER_RANK = 4
MAX_DEC_POS = 8


class InputEncoder(nn.Module):
    """E(X): 2 layer GRU bidirezionale + pooling ad attention a testa singola (SPEC §2.2)."""

    def __init__(self, vocab_size: int) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, D_MODEL, padding_idx=PAD_ID)
        self.gru = nn.GRU(D_MODEL, D_MODEL // 2, num_layers=2, batch_first=True, bidirectional=True)
        self.pool_q = nn.Parameter(torch.zeros(D_MODEL))

    def forward(self, ids: torch.Tensor, mask: torch.Tensor):
        lengths = mask.sum(1).cpu()
        x = self.emb(ids)
        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths, batch_first=True, enforce_sorted=False
        )
        out, _ = self.gru(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=ids.size(1))
        scores = (out @ self.pool_q) / (D_MODEL ** 0.5)
        scores = scores.masked_fill(~mask, float("-inf"))
        alpha = scores.softmax(dim=-1)
        e = (out * alpha.unsqueeze(-1)).sum(1)
        return e, out


class DomainRouter(nn.Module):
    """R_domain: distribuzione sparsa (top-k) sugli adapter di dominio (SPEC §2.1)."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(D_MODEL, D_MODEL), nn.GELU(), nn.Linear(D_MODEL, N_DOMAINS)
        )

    def forward(self, e: torch.Tensor) -> torch.Tensor:
        return self.net(e)


class DomainAdapters(nn.Module):
    """phi_d: adapter rank-4 (LoRA-style) su R_contesto, combinati pesatamente dal router.

    La matrice B è inizializzata a zero: gli adapter partono come identità e possono
    essere innestati a caldo senza alterare il nucleo centrale (SPEC §1, punto 3).
    """

    def __init__(self) -> None:
        super().__init__()
        self.A = nn.Parameter(torch.randn(N_DOMAINS, ADAPTER_RANK, D_STATE) / ADAPTER_RANK)
        self.B = nn.Parameter(torch.zeros(N_DOMAINS, D_STATE, ADAPTER_RANK))

    def forward(self, ctx: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        out = ctx
        for d in range(N_DOMAINS):
            delta = (ctx @ self.A[d].T) @ self.B[d].T
            out = out + weights[:, d : d + 1] * delta
        return out


class TransitionCore(nn.Module):
    """f_theta: 2 layer Transformer con pesi condivisi tra i passi t = 1..K.

    Lo weight tying temporale (SPEC §3.1) consente K passi di profondità logica
    con soli 2 layer fisici.
    """

    def __init__(self) -> None:
        super().__init__()
        self.e_in = nn.Linear(D_MODEL, D_MODEL)
        self.ctx_in = nn.Linear(D_STATE, D_MODEL)
        self.phase_emb = nn.Embedding(N_PHASES, D_MODEL)
        self.conf_in = nn.Linear(1, D_MODEL)
        layer = nn.TransformerEncoderLayer(
            D_MODEL, N_HEADS, D_FF, dropout=0.0,
            batch_first=True, norm_first=True, activation="gelu",
        )
        self.layers = nn.TransformerEncoder(layer, N_CORE_LAYERS, enable_nested_tensor=False)
        self.ctx_head = nn.Linear(D_MODEL, D_STATE)
        self.phase_head = nn.Linear(D_MODEL, N_PHASES)
        self.conf_head = nn.Linear(D_MODEL, 1)
        # Norma targets per il controllo di coerenza (aggiornata in running durante il training)
        self.register_buffer("target_norm", torch.tensor(8.0))

    def step(self, ctx, phase_pred, conf_pred, e):
        """Una transizione (S_{t-1}, E(X)) -> registri grezzi di S_t."""
        e_tok = self.e_in(e).unsqueeze(1)
        s_tok = (self.ctx_in(ctx) + self.phase_emb(phase_pred) + self.conf_in(conf_pred)).unsqueeze(1)
        out = self.layers(torch.cat([e_tok, s_tok], dim=1))[:, 1]
        return {
            "ctx_raw": self.ctx_head(out),
            "phase_logits": self.phase_head(out),
            "conf_logits": self.conf_head(out),  # (B, 1)
        }


class FSMLLM(nn.Module):
    def __init__(self, vocab_size: int) -> None:
        super().__init__()
        self.encoder = InputEncoder(vocab_size)
        self.router = DomainRouter()
        self.adapters = DomainAdapters()
        self.core = TransitionCore()
        self.dec_pos = nn.Embedding(MAX_DEC_POS, D_MODEL)
        dec_layer = nn.TransformerDecoderLayer(
            D_MODEL, N_HEADS, D_FF, dropout=0.0,
            batch_first=True, norm_first=True, activation="gelu",
        )
        self.decoder = nn.TransformerDecoder(dec_layer, N_DEC_LAYERS)
        self.prefix = nn.Linear(D_STATE + D_MODEL + 1, D_MODEL)
        self.out_head = nn.Linear(D_MODEL, vocab_size)
        self.out_head.weight = self.encoder.emb.weight  # tied weights (SPEC §3.1)

    # ------------------------------------------------------------------ encode / routing

    def encode(self, enc_ids: torch.Tensor, mask: torch.Tensor):
        e, memory = self.encoder(enc_ids, mask)
        dom_logits = self.router(e)
        return e, memory, dom_logits

    @staticmethod
    def topk_weights(dom_logits: torch.Tensor, k: int = 2):
        probs = dom_logits.softmax(dim=-1)
        topv, topi = probs.topk(min(k, N_DOMAINS), dim=-1)
        w = torch.zeros_like(probs).scatter_(1, topi, topv)
        return w / w.sum(dim=-1, keepdim=True).clamp_min(1e-8), probs

    # ------------------------------------------------------------------ ciclo di transizione

    def run_core(self, e: torch.Tensor, weights: torch.Tensor, k: int):
        """Esegue il ciclo di transizione per k passi (SPEC §4).

        Il feedback di fase/confidenza al passo successivo è la predizione del passo
        precedente (distaccata): nessun teacher forcing sul loop discreto.
        Ritorna le traiettorie dei registri: ctx (B,k,d_s), phase_logits (B,k,P), conf_logits (B,k).
        """
        batch = e.size(0)
        ctx = torch.zeros(batch, D_STATE, device=e.device)            # S_0: scratchpad vuoto
        phase_pred = torch.zeros(batch, dtype=torch.long, device=e.device)  # S_0: PARSE
        conf_pred = torch.zeros(batch, 1, device=e.device)            # S_0: confidenza 0.0

        ctx_traj = torch.zeros(batch, k, D_STATE, device=e.device)
        phase_traj = torch.zeros(batch, k, N_PHASES, device=e.device)
        conf_traj = torch.zeros(batch, k, device=e.device)

        # Snapshot della norma target: il buffer viene aggiornato in-place a ogni passo,
        # ma il grafo autograd deve riferirsi a una versione stabile (niente inplace su di esso).
        target_norm = self.core.target_norm.detach().clone()

        for t in range(k):
            o = self.core.step(ctx, phase_pred, conf_pred, e)
            # S_t = Quantize(f(E(X), S_{t-1})) + adapter di dominio + controllo coerenza
            ctx_q = fake_quantize_int8(o["ctx_raw"])
            ctx = coherence_project(self.adapters(ctx_q, weights), target_norm)
            ctx_traj[:, t] = ctx
            phase_traj[:, t] = o["phase_logits"]
            conf_traj[:, t] = o["conf_logits"].squeeze(-1)
            with torch.no_grad():
                phase_pred = o["phase_logits"].argmax(dim=-1)
                conf_pred = o["conf_logits"]
                mean_norm = ctx.detach().norm(dim=-1).mean()
                self.core.target_norm.mul_(0.99).add_(0.01 * mean_norm)
        return ctx_traj, phase_traj, conf_traj

    def _prefix_from(self, ctx_S, phase_S, conf_S) -> torch.Tensor:
        """Condizionamento del decodificatore: S_T proiettato in un token prefisso."""
        phase_emb = self.core.phase_emb(phase_S)
        return self.prefix(
            torch.cat([ctx_S, phase_emb, conf_S.unsqueeze(-1)], dim=-1)
        ).unsqueeze(1)

    def _make_prefix_from_traj(self, ctx_traj, phase_traj, conf_traj, s_len: torch.Tensor):
        ar = torch.arange(ctx_traj.size(0), device=ctx_traj.device)
        idx = (s_len - 1).clamp_min(0)
        return self._prefix_from(
            ctx_traj[ar, idx],
            phase_traj[ar, idx].argmax(dim=-1),
            conf_traj[ar, idx].sigmoid(),
        )

    # ------------------------------------------------------------------ decodificatore g_psi

    def decode_train(self, prefix, memory, mem_mask, tgt_ids: torch.Tensor):
        """Teacher forcing: la posizione 0 (prefisso) predice y_1, la posizione i predice y_{i+1}."""
        batch, length = tgt_ids.size()
        tok_emb = self.encoder.emb(tgt_ids[:, :-1])
        pos = self.dec_pos(torch.arange(1, length, device=tgt_ids.device)).unsqueeze(0)
        dec_emb = torch.cat([prefix, tok_emb + pos], dim=1)
        causal = torch.triu(
            torch.ones(dec_emb.size(1), dec_emb.size(1), device=dec_emb.device, dtype=torch.bool),
            diagonal=1,
        )
        out = self.decoder(
            dec_emb, memory,
            tgt_mask=causal,
            memory_key_padding_mask=~mem_mask,
        )
        return self.out_head(out)

    # ------------------------------------------------------------------ training step

    def forward_train(self, batch: dict, return_logits: bool = False):
        """Loss composita (SPEC §5.B semplificata): CE output + CE fase + BCE confidenza.

        Con ``return_logits=True`` restituisce anche i logits del decoder
        (usati dalla distillazione per L_KL); la firma resta compatibile con i
        chiamanti esistenti quando il flag è omesso.
        """
        e, memory, dom_logits = self.encode(batch["enc"], batch["mask"])
        weights, _ = self.topk_weights(dom_logits)
        k = batch["phase_tgt"].size(1)
        ctx_traj, phase_traj, conf_traj = self.run_core(e, weights, k)

        prefix = self._make_prefix_from_traj(ctx_traj, phase_traj, conf_traj, batch["S"])
        logits = self.decode_train(prefix, memory, batch["mask"], batch["ans"])

        ce_out = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)), batch["ans"].reshape(-1), ignore_index=PAD_ID
        )
        phase_ce = F.cross_entropy(
            phase_traj.reshape(-1, N_PHASES), batch["phase_tgt"].reshape(-1)
        )
        conf_bce = F.binary_cross_entropy_with_logits(conf_traj, batch["conf_tgt"])

        loss = ce_out + 1.0 * phase_ce + 0.5 * conf_bce
        comps = {"ce": ce_out.item(), "phase": phase_ce.item(), "conf": conf_bce.item()}
        if return_logits:
            return loss, comps, logits
        return loss, comps

    # ------------------------------------------------------------------ inferenza

    @torch.no_grad()
    def generate(self, batch: dict, k: int, tau: float = 0.5, max_new: int = 4) -> dict:
        """Inferenza completa: ciclo fino a HALT (conf > tau) o t = K, poi decodifica greedy."""
        e, memory, dom_logits = self.encode(batch["enc"], batch["mask"])
        weights, probs = self.topk_weights(dom_logits)
        batch_size = e.size(0)
        mask = batch["mask"]

        # --- ciclo di transizione con early exit (SPEC §4)
        halted = torch.zeros(batch_size, dtype=torch.bool, device=e.device)
        t_used = torch.zeros(batch_size, dtype=torch.long, device=e.device)
        ctx_fin = torch.zeros(batch_size, D_STATE, device=e.device)
        phase_fin = torch.zeros(batch_size, dtype=torch.long, device=e.device)
        conf_fin = torch.zeros(batch_size, device=e.device)

        ctx = torch.zeros(batch_size, D_STATE, device=e.device)
        phase_pred = torch.zeros(batch_size, dtype=torch.long, device=e.device)
        conf_pred = torch.zeros(batch_size, 1, device=e.device)

        for t in range(1, k + 1):
            o = self.core.step(ctx, phase_pred, conf_pred, e)
            ctx_q = fake_quantize_int8(o["ctx_raw"])
            ctx = coherence_project(self.adapters(ctx_q, weights), self.core.target_norm)
            phase_pred = o["phase_logits"].argmax(dim=-1)
            conf_pred = o["conf_logits"]
            conf_now = conf_pred.squeeze(-1)
            newly = (~halted) & (conf_now > tau)
            if bool(newly.any()):
                t_used[newly] = t
                ctx_fin[newly] = ctx[newly]
                phase_fin[newly] = phase_pred[newly]
                conf_fin[newly] = conf_now[newly]
                halted |= newly
            if bool(halted.all()):
                break

        unfinished = ~halted  # mai haltato: usa lo stato al passo K
        if bool(unfinished.any()):
            t_used[unfinished] = k
            ctx_fin[unfinished] = ctx[unfinished]
            phase_fin[unfinished] = phase_pred[unfinished]
            conf_fin[unfinished] = conf_now[unfinished]

        # --- decodifica greedy g_psi(y | y_<j, S_T, E(X))
        prefix = self._prefix_from(ctx_fin, phase_fin, conf_fin)
        cur = prefix
        gen: list[torch.Tensor] = []
        for _ in range(max_new):
            causal = torch.triu(
                torch.ones(cur.size(1), cur.size(1), device=cur.device, dtype=torch.bool),
                diagonal=1,
            )
            out = self.decoder(cur, memory, tgt_mask=causal, memory_key_padding_mask=~mask)
            nxt = self.out_head(out[:, -1]).argmax(dim=-1)
            gen.append(nxt)
            tok_emb = self.encoder.emb(nxt)
            pos = self.dec_pos(torch.full((batch_size,), cur.size(1), device=cur.device, dtype=torch.long))
            cur = torch.cat([cur, (tok_emb + pos).unsqueeze(1)], dim=1)
            if bool((nxt == EOS_ID).all()):
                break

        return {"gen": gen, "t_used": t_used, "halted": halted, "route": probs}