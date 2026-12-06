# AGENTS.md — Regole del progetto

## Lingua

- **Tutto il progetto è scritto in italiano**: documentazione (`README.md`, `SPEC.md`),
  commenti e docstring nel codice, log di training/valutazione, messaggi di errore,
  etichette dei dataset sintetici e messaggi di commit.
- Gli **identificatori del codice** (variabili, funzioni, classi, file) restano in inglese,
  secondo la convenzione Python.
- I **termini tecnici stabiliti** possono restare in inglese quando non esiste un equivalente
  italiano in uso (checkpoint, loss, early-exit, adapter, LoRA, transformer, benchmark, batch).
- La regola vale anche per i contenuti generati in futuro: nuovi moduli, script, test e
  notebook seguono la stessa lingua.

## Convenzioni rapide

- I dataset sintetici sono cache-ati in `data/{nome}_n{n}_s{seed}.json`; per rigenerarli
  cancellare i file (il nome include n e seed, quindi cache diverse non si scambiano).
- Le costanti di architettura stanno in testa a `fsm_llm/model.py`; i parametri di
  generazione dei dati in `fsm_llm/data.py`; la quantizzazione finta in `fsm_llm/state.py`.
- L'elenco completo dei parametri configurabili (flag CLI e costanti) è nella sezione
  **Configurazione** del `README.md`.
- Pipeline di riferimento: `python run_step1.py` (training + valutazione); i risultati
  consolidati sono in `checkpoints/step1_results.json` e nel `README.md`.