"""Modello FSM-LLM (SPEC §2-§4).

Componenti:
  * ``InputEncoder``   — E(X): GRU bidirezionale a 2 layer + attention pooling a testa singola
  * ``DomainRouter``   — R_domain: routing top-k sugli adapter di dominio (supervisionato con CE)
  * ``DomainAdapters`` — phi_d: adapter in stile LoRA rank-4 su R_contesto (innestabili a caldo)
  * ``TransitionCore`` — f_theta: pesi condivisi tra i passi t = 1..K (weight tying temporale)
  * ``FSMLLM``         — ciclo di transizione multipasso + decodificatore leggero g_psi

Configurazioni (``ModelConfig``, in testa al file come da convenzione):
  * ``piccolo`` — prototipo Step 1 (~0.9M parametri, training rapido anche su CPU);
  * ``step2``   — target SPEC §3.1 (~7.3M parametri con vocabolario BPE 256).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .state import coherence_project, fake_quantize_int8
from .vocab import EOS_ID, PAD_ID


@dataclass(frozen=True)
class ModelConfig:
    """Dimensioni del modello (SPEC §3.1). Le costanti di architettura stanno qui."""

    d_model: int
    d_state: int
    n_heads: int
    d_ff: int
    n_core_layers: int
    n_dec_layers: int
    n_phases: int = 6
    n_domains: int = 4
    adapter_rank: int = 4
    max_dec_pos: int = 8
    route_weight: float = 1.0  # peso della supervisione diretta del router (SPEC §2.1)

    @staticmethod
    def piccolo() -> "ModelConfig":
        """Prototipo Step 1: ~0.9M parametri (33 token di vocabolario)."""
        return ModelConfig(d_model=128, d_state=64, n_heads=4, d_ff=256,
                           n_core_layers=2, n_dec_layers=2)

    @staticmethod
    def step2() -> "ModelConfig":
        """Target Step 2 / SPEC §3.1: ~7.3M parametri con vocabolario BPE 256."""
        return ModelConfig(d_model=384, d_state=128, n_heads=6, d_ff=768,
                           n_core_layers=2, n_dec_layers=2)


SCALES = {"piccolo": ModelConfig.piccolo, "step2": ModelConfig.step2}


def get_config(name: str) -> ModelConfig:
    """Costruisce la configurazione per nome (usata da train/distill/evaluate dagli args del ckpt)."""
    try:
        return SCALES[name]()
    except KeyError:
        raise ValueError(f"scale sconosciuta '{name}' (disponibili: {sorted(SCALES)})") from None


class InputEncoder(nn.Module):
    """E(X): 2 layer GRU bidirezionale + pooling ad attention a testa singola (SPEC §2.2)."""

    def __init__(self, vocab_size: int, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.emb = nn.Embedding(vocab_size, cfg.d_model, padding_idx=PAD_ID)
        self.gru = nn.GRU(cfg.d_model, cfg.d_model // 2, num_layers=2, batch_first=True, bidirectional=True)
        self.pool_q = nn.Parameter(torch.zeros(cfg.d_model))

    def forward(self, ids: torch.Tensor, mask: torch.Tensor):
        lengths = mask.sum(1).cpu()
        x = self.emb(ids)
        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths, batch_first=True, enforce_sorted=False
        )
        out, _ = self.gru(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=ids.size(1))
        scores = (out @ self.pool_q) / (self.cfg.d_model ** 0.5)
        scores = scores.masked_fill(~mask, float("-inf"))
        alpha = scores.softmax(dim=-1)
        e = (out * alpha.unsqueeze(-1)).sum(1)
        return e, out


class DomainRouter(nn.Module):
    """R_domain: distribuzione sparsa (top-k) sugli adapter di dominio (SPEC §2.1).

    È supervisionato direttamente con cross-entropy sul dominio dell'esempio
    (il marcatore in testa all'input rende il task apprendibile): senza
    supervisione diretta il router non si addestrava (routing ~0.37 su 2 domini,
    vedi README — Binario 1).
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.net = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_model), nn.GELU(), nn.Linear(cfg.d_model, cfg.n_domains)
        )

    def forward(self, e: torch.Tensor) -> torch.Tensor:
        return self.net(e)


class DomainAdapters(nn.Module):
    """phi_d: adapter rank-4 (LoRA-style) su R_contesto, combinati pesatamente dal router.

    La matrice B è inizializzata a zero: gli adapter partono come identità e possono
    essere innestati a caldo senza alterare il nucleo centrale (SPEC §1, punto 3).
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        r, d_s, n_d = cfg.adapter_rank, cfg.d_state, cfg.n_domains
        self.A = nn.Parameter(torch.randn(n_d, r, d_s) / r)
        self.B = nn.Parameter(torch.zeros(n_d, d_s, r))

    def forward(self, ctx: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        out = ctx
        for d in range(self.cfg.n_domains):
            delta = (ctx @ self.A[d].T) @ self.B[d].T
            out = out + weights[:, d : d + 1] * delta
        return out


class TransitionCore(nn.Module):
    """f_theta: layer Transformer con pesi condivisi tra i passi t = 1..K.

    Lo weight tying temporale (SPEC §3.1) consente K passi di profondità logica
    con pochi layer fisici.
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d, d_s = cfg.d_model, cfg.d_state
        self.e_in = nn.Linear(d, d)
        self.ctx_in = nn.Linear(d_s, d)
        self.phase_emb = nn.Embedding(cfg.n_phases, d)
        self.conf_in = nn.Linear(1, d)
        layer = nn.TransformerEncoderLayer(
            d, cfg.n_heads, cfg.d_ff, dropout=0.0,
            batch_first=True, norm_first=True, activation="gelu",
        )
        self.layers = nn.TransformerEncoder(layer, cfg.n_core_layers, enable_nested_tensor=False)
        self.ctx_head = nn.Linear(d, d_s)
        self.phase_head = nn.Linear(d, cfg.n_phases)
        self.conf_head = nn.Linear(d, 1)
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
    def __init__(self, vocab_size: int, cfg: ModelConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or ModelConfig.piccolo()
        cfg = self.cfg
        self.encoder = InputEncoder(vocab_size, cfg)
        self.router = DomainRouter(cfg)
        self.adapters = DomainAdapters(cfg)
        self.core = TransitionCore(cfg)
        self.dec_pos = nn.Embedding(cfg.max_dec_pos, cfg.d_model)
        dec_layer = nn.TransformerDecoderLayer(
            cfg.d_model, cfg.n_heads, cfg.d_ff, dropout=0.0,
            batch_first=True, norm_first=True, activation="gelu",
        )
        self.decoder = nn.TransformerDecoder(dec_layer, cfg.n_dec_layers)
        self.prefix = nn.Linear(cfg.d_state + cfg.d_model + 1, cfg.d_model)
        self.out_head = nn.Linear(cfg.d_model, vocab_size)
        self.out_head.weight = self.encoder.emb.weight  # tied weights (SPEC §3.1)

    # ------------------------------------------------------------------ encode / routing

    def encode(self, enc_ids: torch.Tensor, mask: torch.Tensor):
        e, memory = self.encoder(enc_ids, mask)
        dom_logits = self.router(e)
        return e, memory, dom_logits

    def topk_weights(self, dom_logits: torch.Tensor, k: int = 2):
        n_d = self.cfg.n_domains
        probs = dom_logits.softmax(dim=-1)
        topv, topi = probs.topk(min(k, n_d), dim=-1)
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
        d_s, n_p = self.cfg.d_state, self.cfg.n_phases
        ctx = torch.zeros(batch, d_s, device=e.device)            # S_0: scratchpad vuoto
        phase_pred = torch.zeros(batch, dtype=torch.long, device=e.device)  # S_0: PARSE
        conf_pred = torch.zeros(batch, 1, device=e.device)            # S_0: confidenza 0.0

        ctx_traj = torch.zeros(batch, k, d_s, device=e.device)
        phase_traj = torch.zeros(batch, k, n_p, device=e.device)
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
                if self.training:
                    # EMA della norma media degli stati: solo in training, così la
                    # valutazione/export è deterministica e non muta il checkpoint.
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
        # Clamp anche in alto: con k < S (es. verifica teacher-forcing con k=1) la
        # traiettoria ha meno colonne di S e l'indice non può eccedere k-1.
        idx = (s_len - 1).clamp(0, ctx_traj.size(1) - 1)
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

    def forward_train(self, batch: dict, return_logits: bool = False, return_extras: bool = False):
        """Loss composita (SPEC §5.B): CE output + CE fase + BCE confidenza + CE router.

        Con ``return_logits=True`` restituisce anche i logits del decoder; con
        ``return_extras=True`` restituisce un dizionario con logits e traiettorie
        dei registri (usate dalla distillazione per L_KL e L_state). La firma resta
        compatibile con i chiamanti esistenti quando i flag sono omessi.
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
            phase_traj.reshape(-1, self.cfg.n_phases), batch["phase_tgt"].reshape(-1)
        )
        conf_bce = F.binary_cross_entropy_with_logits(conf_traj, batch["conf_tgt"])
        # Supervisione diretta del router: R_domain deve riflettere il dominio dell'esempio.
        # Senza questo termine il router non si addestrava (routing ~0.37, vedi README).
        route_ce = F.cross_entropy(dom_logits, batch["domain"])

        loss = ce_out + 1.0 * phase_ce + 0.5 * conf_bce + self.cfg.route_weight * route_ce
        comps = {
            "ce": ce_out.item(),
            "phase": phase_ce.item(),
            "conf": conf_bce.item(),
            "route": route_ce.item(),
        }
        if return_extras:
            return loss, comps, {
                "logits": logits,
                "ctx_traj": ctx_traj,
                "phase_traj": phase_traj,
                "conf_traj": conf_traj,
            }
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
        d_s = self.cfg.d_state

        # --- ciclo di transizione con early exit (SPEC §4)
        halted = torch.zeros(batch_size, dtype=torch.bool, device=e.device)
        t_used = torch.zeros(batch_size, dtype=torch.long, device=e.device)
        phase_fin = torch.zeros(batch_size, dtype=torch.long, device=e.device)
        conf_fin = torch.zeros(batch_size, device=e.device)
        ctx_fin = torch.zeros(batch_size, d_s, device=e.device)

        ctx = torch.zeros(batch_size, d_s, device=e.device)
        phase_pred = torch.zeros(batch_size, dtype=torch.long, device=e.device)
        conf_pred = torch.zeros(batch_size, 1, device=e.device)
        conf_now = conf_pred.squeeze(-1)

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