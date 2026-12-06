# Changelog

Tutte le novità rilevanti di questo progetto sono documentate in questo file.
Il formato segue [Keep a Changelog](https://keepachangelog.com/it/1.1.0/),
il versionamento segue [Semantic Versioning](https://semver.org/lang/it/).

## [0.2.0] — 2026-12-06

### Aggiunto

- **Step 2 completo** (roadmap SPEC §7): scale-up a ~8M parametri, tokenizer BPE,
  QAT reale e distillazione da teacher più forte, con export INT8 sotto i 10MB.
- **Tokenizer BPE** (`fsm_llm/bpe.py`): vocabolario 256 token con id 0–32 condivisi
  con il vocabolario a caratteri (stessa codifica dei token comuni);
  compressione dell'input ~3.5x. Asset committato in `assets/bpe256.json`.
- **Quantization-aware training** (`fsm_llm/qat.py`): `FakeQuantLinear` con
  Straight-Through Estimator per il training (chiavi state_dict invariate, quindi
  checkpoint compatibili con e senza QAT) ed export INT8 reale (pesi `torch.int8`
  + scala float per canale-uscita) in `fsm_llm/export_int8.py`, con verifica di
  qualità (diff logit, argmax agreement, accuratezza fp32 → int8).
- **Distillazione completa** (`fsm_llm/distill.py`): loss
  `L_composita + α·L_state + β·L_KL(T) + λ·L_ponder` con teacher Transformer
  "forte" (~14M parametri) e temperatura T=2 (scaling T² di Hinton);
  `L_state` allinea gli stati interni dello studente al teacher, `L_ponder`
  è un surrogate del costo atteso `E[T]/k` per l'early-exit.
- **Dataset v2** (`fsm_llm/data.py`): 4 domini bilanciati — `logica`,
  `logica_profonda` (annidamenti più profondi), `aritmetica` (modulare) e
  `aritmetica_portata` (multi-cifra con riporto). Cache versionata
  (`data/{nome}_v2_n{n}_s{seed}.json`).
- **Routing di dominio appreso**: loss `route_ce` nel training (l'accuratezza di
  routing passa da 0.373 ± 0.220 a 1.000).
- **Pipeline** `run_step2.py` (BPE → training+QAT → distillazione → valutazione →
  export INT8, ogni passo in un processo separato) e **report HTML** delle
  previsioni (`report_predictions.py` → `reports/predictions.html`).
- Test: BPE (`tests/test_bpe.py`), QAT/export (`tests/test_qat.py`), temperatura
  KL e costo ponderato (`tests/test_distill.py`), domini v2 (`tests/test_data.py`),
  regressione del prefisso con k=1 (`tests/test_model.py`).

### Modificato

- `evaluate.py`: metriche per i 4 domini, scala/tokenizer letti dagli args del
  checkpoint (stesso comando valuta checkpoint Step 1 e Step 2), decodifica fino a
  6 token (risposte con riporto).
- `demo_predictions.py`: 4 domini, args del checkpoint, T usato e halt per esempio.
- `run_step1.py`: passa esplicitamente `--scale piccolo --tokenizer caratteri`
  (i default di `train.py` sono ora Step 2).
- **Fix**: il buffer EMA `target_norm` della proiezione di coerenza viene
  aggiornato solo in training (valutazione ed export deterministici); clamp
  superiore dell'indice del prefisso nel forward teacher-forcing (evitava
  out-of-bounds con `k < S`, come nella verifica dell'export).

### Note

- Il modello Step 2 (7.96M parametri) si esporta in **8.29MB INT8** (target SPEC
  < 10MB) con argmax agreement 0.984–0.987 rispetto a fp32 e nessuna perdita di
  accuratezza teacher-forcing sul campione di verifica.
- **Risultati Step 2** (media ± deviazione su 3 seed, tabelle in `README.md`):
  routing 1.000 ± 0.000; picco 0.525 ± 0.004 a K=8 (baseline); la distillazione
  dal teacher forte migliora il low-budget (K=1: 0.053 → 0.215, K=2: 0.284 →
  0.454) ma non il picco; `aritmetica_portata` ≈ 0.001 resta un limite aperto.
- **Licenza**: nessuna (scelta deliberata; tutti i diritti riservati).

## [0.1.0] — Step 1

- Prototipo Step 1: loop FSM con quantizzazione finta INT8, ~0.9M parametri,
  vocabolario a caratteri, 2 domini (logica proposizionale, aritmetica modulare),
  teacher Transformer e prima (negativa) validazione della distillazione.
  Risultati multi-seed e note in `README.md`.