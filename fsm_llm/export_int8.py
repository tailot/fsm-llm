"""Export INT8 e verifica di qualità (SPEC §5 Fase C, §3.1: target < 10 MB su disco).

Converte i pesi matriciali del checkpoint (Linear/Embedding) in INT8 simmetrico
con scala float per canale-uscita, salva il file ``*_int8.pt`` e misura l'impatto
sul qualità rispetto al modello fp32 su un campione del test set:

  * errore massimo assoluto sui logit (teacher forcing);
  * agreement dell'argmax (la decisione top-1 cambia?):
  * accuratezza teacher-forcing fp32 vs INT8.

Scala e tokenizer sono letti dagli args del checkpoint (come in ``evaluate.py``).

Uso:
    python -m fsm_llm.export_int8 --ckpt checkpoints/step2.pt --out checkpoints/step2_int8.pt
"""

from __future__ import annotations

import argparse
import os

import torch

from .data import cache_path, collate, load_or_generate
from .model import FSMLLM, get_config
from .qat import dequantize_state_int8, quantize_state_int8
from .train import BPE_PATH, CKPT_DIR, build_tokenizer
from .vocab import PAD_ID


def _to_device(batch: dict, device: str) -> dict:
    return {k: v.to(device) for k, v in batch.items() if torch.is_tensor(v)}


@torch.no_grad()
def _collect(model, sample, vocab, device, batch_size: int):
    """Forward teacher-forcing sul campione: logit concatenato + accuratezza (posizioni valide)."""
    logits_list, correct, total = [], 0, 0
    model.eval()
    for i in range(0, len(sample), batch_size):
        b = _to_device(collate(sample[i : i + batch_size], vocab, k=1), device)
        _, _, extras = model.forward_train(b, return_extras=True)
        logits = extras["logits"]
        mask = b["ans"] != PAD_ID
        pred = logits.argmax(dim=-1)
        correct += int((pred == b["ans"])[mask].sum())
        total += int(mask.sum())
        logits_list.append(logits)
    return torch.cat(logits_list, dim=0), correct / max(total, 1)


def main(argv=None):
    ap = argparse.ArgumentParser(description="FSM-LLM — export INT8 e verifica di qualità")
    ap.add_argument("--ckpt", type=str, default=os.path.join(CKPT_DIR, "step2.pt"))
    ap.add_argument("--out", type=str, default=None,
                    help="default: stesso percorso del ckpt con suffisso _int8.pt")
    ap.add_argument("--n-sample", type=int, default=512, help="esempi del test per la verifica")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--batch", type=int, default=64)
    args = ap.parse_args(argv)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    ck_args = ckpt.get("args") or {}
    scale = ck_args.get("scale", "piccolo")
    tokenizer = ck_args.get("tokenizer", "caratteri")
    bpe_path = ck_args.get("bpe_path", BPE_PATH)

    vocab = build_tokenizer(argparse.Namespace(tokenizer=tokenizer, bpe_path=bpe_path))
    model = FSMLLM(len(vocab), get_config(scale)).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    out = args.out or (os.path.splitext(args.ckpt)[0] + "_int8.pt")
    out_dir = os.path.dirname(out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    # Campione dal test set (stessa convenzione di evaluate.py: seed + 2)
    sample = load_or_generate(
        args.n_sample, args.seed + 2, cache_path("test", args.n_sample, args.seed + 2)
    )
    logits_fp32, acc_fp32 = _collect(model, sample, vocab, device, args.batch)

    # Quantizzazione e salvataggio
    qsd = quantize_state_int8(model)
    n_params = sum(p.numel() for p in model.parameters())
    n_int8 = sum(v.numel() for v in qsd.values() if v.dtype == torch.int8)
    torch.save(
        {
            "model": qsd,
            "meta": {
                "source": args.ckpt,
                "scale": scale,
                "tokenizer": tokenizer,
                "vocab_size": len(vocab),
                "params": n_params,
                "int8_params": n_int8,
            },
        },
        out,
    )

    # Verifica: modello ricostruito dai tensori int8 + scale
    model_q = FSMLLM(len(vocab), get_config(scale)).to(device)
    model_q.load_state_dict(dequantize_state_int8(qsd))
    logits_q, acc_q = _collect(model_q, sample, vocab, device, args.batch)

    max_abs = (logits_fp32 - logits_q).abs().max().item()
    agree = (logits_fp32.argmax(dim=-1) == logits_q.argmax(dim=-1)).float().mean().item()
    fp32_mb = n_params * 4 / 1e6
    size_mb = os.path.getsize(out) / 1e6

    print(f"parametri: {n_params:,} fp32 (~{fp32_mb:.1f} MB) | quantizzati: {n_int8:,} | "
          f"file su disco: {size_mb:.2f} MB")
    print(f"verifica su {len(sample)} esempi: max |diff-logit| {max_abs:.4f} | "
          f"argmax agreement {agree:.4f} | acc teacher-forcing {acc_fp32:.4f} -> {acc_q:.4f}")
    print(f"export -> {out}")


if __name__ == "__main__":
    main()