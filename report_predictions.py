"""Genera un report HTML con le previsioni del modello, per dominio.

Stessa logica di ``demo_predictions.py`` (scala/tokenizer dal checkpoint, generatore
dati cache-ato), ma scrive una pagina HTML statica apribile in un browser — pensato
come artefatto di pubblicazione, senza dipendenze esterne.

Uso:
    python report_predictions.py [--ckpt checkpoints/step2.pt] [--n 8] [--k 8] [--out reports/predictions.html]
"""
import argparse
import html
import os
import time

import torch

from fsm_llm import data
from fsm_llm.bpe import BPETokenizer
from fsm_llm.model import SCALES, FSMLLM, get_config
from fsm_llm.vocab import Vocab

_ROOT = os.path.dirname(os.path.abspath(__file__))
BPE_PATH = os.path.join(_ROOT, "assets", "bpe256.json")

CSS = """
body { font-family: 'Segoe UI', system-ui, sans-serif; margin: 0; background: #0f1117; color: #e6e6e6; }
header { padding: 28px 36px; background: #161a23; border-bottom: 1px solid #2a2f3a; }
h1 { margin: 0 0 6px; font-size: 22px; }
h2 { font-size: 17px; margin: 28px 0 10px; color: #9ecbff; }
.meta { color: #9aa4b2; font-size: 13px; }
main { padding: 8px 36px 40px; max-width: 1100px; margin: 0 auto; }
table { border-collapse: collapse; width: 100%; font-size: 14px; margin-bottom: 8px; }
th, td { text-align: left; padding: 7px 10px; border-bottom: 1px solid #262b36; }
th { color: #9aa4b2; font-weight: 600; font-size: 12px; text-transform: uppercase; letter-spacing: .04em; }
td.mono, th.mono { font-family: Consolas, monospace; }
.ok { color: #7ee787; font-weight: 600; }
.err { color: #ff7b72; font-weight: 600; }
.badge { display: inline-block; padding: 2px 8px; border-radius: 10px; background: #21262d; font-size: 12px; color: #9ecbff; }
footer { padding: 18px 36px; color: #6b7280; font-size: 12px; border-top: 1px solid #2a2f3a; }
"""


def main():
    ap = argparse.ArgumentParser(description="Report HTML delle previsioni FSM-LLM")
    ap.add_argument("--ckpt", default=os.path.join(_ROOT, "checkpoints", "step2.pt"))
    ap.add_argument("--n", type=int, default=8, help="esempi per dominio")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--seed", type=int, default=99)
    ap.add_argument("--scale", choices=sorted(SCALES), default=None)
    ap.add_argument("--tokenizer", choices=["caratteri", "bpe"], default=None)
    ap.add_argument("--bpe-path", type=str, default=None)
    ap.add_argument("--out", default=os.path.join(_ROOT, "reports", "predictions.html"))
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    ck_args = ck.get("args") or {}
    scale = args.scale or ck_args.get("scale", "piccolo")
    tokenizer = args.tokenizer or ck_args.get("tokenizer", "caratteri")
    bpe_path = args.bpe_path or ck_args.get("bpe_path", BPE_PATH)

    vocab = BPETokenizer.load(bpe_path) if tokenizer == "bpe" else Vocab()
    model = FSMLLM(len(vocab), get_config(scale)).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())

    n_d = len(data.DOMAINS)
    examples = data.load_or_generate(n_d * args.n, args.seed, data.cache_path("demo", n_d * args.n, args.seed))
    by_dom = {d: [e for e in examples if e["domain"] == d][: args.n] for d in range(n_d)}

    sections = []
    tot_ok = tot = 0
    for d in range(n_d):
        rows = []
        dom_ok = 0
        if by_dom[d]:
            batch = {k: v.to(device) for k, v in data.collate(by_dom[d], vocab, k=args.k).items() if torch.is_tensor(v)}
            out = model.generate(batch, k=args.k, max_new=6)
            gen = torch.stack(out["gen"], dim=1)
            route_argmax = out["route"].argmax(dim=-1).tolist()
            for i, ex in enumerate(by_dom[d]):
                text = ""
                for tok in gen[i].tolist():
                    if tok == vocab.eos:
                        break
                    text += vocab.id2tok[tok]
                ok = text == ex["answer"]
                dom_ok += int(ok)
                tot_ok += int(ok)
                tot += 1
                cls = "ok" if ok else "err"
                mark = "OK" if ok else "ERR"
                route_ok = "sì" if route_argmax[i] == d else "no"
                rows.append(
                    f"<tr><td class='mono'>{html.escape(ex['input'])}</td>"
                    f"<td class='mono'>{html.escape(ex['answer'])}</td>"
                    f"<td class='mono'>{html.escape(text)}</td>"
                    f"<td class='{cls}'>{mark}</td>"
                    f"<td>{int(out['t_used'][i])}</td>"
                    f"<td>{'sì' if bool(out['halted'][i]) else 'no'}</td>"
                    f"<td>{route_ok}</td></tr>"
                )
        acc = dom_ok / max(len(by_dom[d]), 1)
        sections.append(
            f"<h2>{html.escape(data.DOMAINS[d])} <span class='badge'>{dom_ok}/{len(by_dom[d])} corrette</span></h2>"
            "<table><thead><tr><th>Input</th><th>Atteso</th><th>Predizione</th><th>Esito</th>"
            "<th>T usato</th><th>Halt</th><th>Router ok</th></tr></thead><tbody>"
            + "".join(rows) + "</tbody></table>"
        )
        print(f"{data.DOMAINS[d]}: {dom_ok}/{len(by_dom[d])}")

    acc_tot = tot_ok / max(tot, 1)
    doc = f"""<!doctype html>
<html lang="it"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>FSM-LLM — report previsioni</title>
<style>{CSS}</style></head>
<body>
<header>
<h1>FSM-LLM — report previsioni</h1>
<div class="meta">
checkpoint <code>{html.escape(os.path.basename(args.ckpt))}</code> ·
scala <span class="badge">{html.escape(scale)}</span> ·
tokenizer <span class="badge">{html.escape(tokenizer)}</span> ·
{n_params:,} parametri · K={args.k} · seed demo {args.seed} ·
generato il {time.strftime('%Y-%m-%d %H:%M')}
</div>
</header>
<main>
<p>Accuratezza complessiva sul campione demo: <strong>{tot_ok}/{tot} ({acc_tot:.2f})</strong>.
Ogni riga mostra un esempio generato, la risposta attesa e quella predetta dal modello;
«T usato» è il budget di passi del loop FSM, «Halt» indica se il modello si è fermato
da solo (confidenza &gt; τ) prima del budget, «Router ok» se l'adapter di dominio
selezionato corrisponde a quello corretto.</p>
{''.join(sections)}
</main>
<footer>FSM-LLM — prototipo simbolico (roadmap SPEC). Report generato con <code>report_predictions.py</code>.</footer>
</body></html>
"""
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write(doc)
    print(f"report -> {args.out}")


if __name__ == "__main__":
    main()