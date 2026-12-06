# FSM-LLM — Step 1: Prototipo Simbolico

Implementazione dello **Step 1** della roadmap in [`SPEC.md`](SPEC.md): il loop ricorsivo
a macchina a stati finiti in PyTorch con **quantizzazione finta (fake quant INT8)**,
testato su dataset sintetici di **logica proposizionale** e **aritmetica modulare**.

## Architettura

Registro di stato esplicito `S_t = [R_contesto, R_fase, R_confidenza]`:

- `R_contesto` — scratchpad continuo (64 dim), aggiornato dal core di transizione;
- `R_fase` — fase discreta: `PARSE → DECOMPOSE → HYPOTHESIZE → VERIFY → SYNTHESIZE → HALT`;
- `R_confidenza` — scalare in [0,1], guida l'early-exit (ACT): il loop si ferma appena
  la confidenza supera la soglia τ (default 0.5) o si esaurisce il budget K.

Ogni passo del loop:

```
S_t = Coerenza( Adapter_dominio( QuantInt8( f(E(X), S_{t-1}) ) ) )
```

- `E(X)` — encoder: embedding + BiGRU + attention pooling;
- `f` — **core di transizione weight-tied**: TransformerEncoder condiviso su `[e_tok, s_tok]`,
  con testine per contesto, fase e confidenza; il peso di output del decoder è legato
  all'embedding d'ingresso;
- `QuantInt8` — fake quantizzazione simmetrica per-esempio con STE (gradienti approssimati);
- `Adapter_dominio` — LoRA rank-4 (inizializzati a zero) applicati dopo la quantizzazione,
  selezionati dal `DomainRouter` (2 domini: logica, aritmetica);
- `Coerenza` — proiezione soft che richiama la norma del contesto verso un target mobile
  (EMA), per impedire drift del registro.

Il decoder (cross-attention sulla memoria dell'encoder + prefix token derivato da `S_T`)
genera la risposta in modo greedy; il training usa teacher forcing sulla fase e
feedback **discreto** (argmax staccato) nel loop FSM — niente teacher forcing sul loop ricorsivo.

**Dimensione: 894.312 parametri (~0.89 MB in INT8)** — il target di 7.5M della spec
richiederà scale-up (Step 2+) con distillazione.

## Dati sintetici

- **Logica proposizionale**: formule su `p,q,r` con `& | ~ >`, valutazione con
  assegnazione casuale `p,q,r ∈ {0,1}`; `T*` = numero di nodi interni dell'albero
  (passi minimi attesi).
- **Aritmetica modulare**: catene annidate a sinistra `(((a0 + a1) * a2) % m`, con
  `m ∈ {3,5,7,11,13}`; `T*` = numero di operazioni.
- Schedule di fase: `[PARSE, DECOMPOSE] + [VERIFY]*(T*-1) + [SYNTHESIZE]`, lunghezza
  `T*+2 ≤ K_TRAIN = 8`; target di confidenza = 1 dagli ultimi `T*-1` passi in poi.

Vocabolario a livello di carattere (31 token: simboli di formule ed espressioni, cifre,
marcatori di dominio, token speciali); BPE è rimandato alla spec originale. Un test di
regressione (`tests/test_vocab.py`) verifica che ogni carattere dei dati generati sia coperto.

## Come eseguire

```powershell
pip install -r requirements.txt          # torch (CPU o CUDA); oppure: pip install -e .

# training completo (GPU, ~11 min su RTX con CUDA)
python run_step1.py                      # = train (20 epoch, 12k esempi) + evaluate

# oppure separatamente
python -m fsm_llm.train --epochs 20 --batch 256 --lr 4e-4 --train-n 12000 --val-n 1500
python -m fsm_llm.evaluate --ckpt checkpoints/step1.pt --ks 1 2 4 8 16

# previsioni di esempio
python demo_predictions.py --n 6

# test unitari (invarianti dati e vocabolario, quantizzazione, smoke del modello)
python -m pytest tests -v
```

I dataset sintetici sono cache-ati in `data/` (il nome include n e seed); per rigenerare
li cancellare. Il checkpoint migliore per val-loss sta in `checkpoints/step1.pt`.

## Configurazione

Il progetto è configurabile su due livelli: **flag CLI** (eseguibili a runtime) e
**costanti di modulo** (modificando i file sorgente).

### Training — `python -m fsm_llm.train`

| Flag | Default | Significato |
|---|---|---|
| `--epochs` | 20 | numero di epoche |
| `--batch` | 64 | dimensione del batch |
| `--lr` | 3e-4 | learning rate (Adam + cosine) |
| `--seed` | 1234 | seed di dati, shuffle e init |
| `--train-n` | 12000 | esempi di training |
| `--val-n` | 1500 | esempi di validazione |
| `--k` | 8 (`K_TRAIN`) | budget di passi interni del loop FSM |
| `--out` | `checkpoints/step1.pt` | percorso del checkpoint (best val-loss) |

### Valutazione — `python -m fsm_llm.evaluate`

| Flag | Default | Significato |
|---|---|---|
| `--ckpt` | `checkpoints/step1.pt` | checkpoint da valutare |
| `--test-n` | 3000 | esempi di test (seed = seed del train + 2) |
| `--seed` | 1234 | seed del test |
| `--batch` | 256 | batch di inferenza |
| `--tau` | 0.5 | soglia di confidenza per l'early-exit |
| `--ks` | 1 2 4 8 16 | budget K da valutare (sweep) |
| `--out` | `checkpoints/step1_results.json` | JSON dei risultati |

`demo_predictions.py` accetta `--ckpt`, `--n` (esempi per dominio), `--k`, `--seed`.
`run_step1.py` inoltra i flag al training dopo il separatore `--`
(es. `python run_step1.py -- --epochs 5`).

### Distillazione ridotta — `python -m fsm_llm.distill`

| Flag | Default | Significato |
|---|---|---|
| `--epochs` | 20 | epoche dello studente |
| `--teacher-epochs` | 20 | epoche del teacher (se non riutilizzato) |
| `--teacher-lr` | 1e-3 | learning rate del teacher |
| `--teacher-ckpt` | `checkpoints/teacher_s{seed}.pt` | teacher da riutilizzare (altrimenti ne allena uno) |
| `--beta` | 1.0 | peso di L_KL nella loss dello studente |
| `--out` | `checkpoints/step2_kd.pt` | checkpoint dello studente (best val-loss pura) |

Gli altri flag (`--seed`, `--batch`, `--lr`, `--train-n`, `--val-n`, `--k`) coincidono
con quelli del training standard.

### Costanti di architettura — `fsm_llm/model.py`

`D_MODEL=128`, `D_STATE=64`, `N_HEADS=4`, `D_FF=256`, `N_CORE_LAYERS=2`,
`N_DEC_LAYERS=2`, `N_PHASES=6`, `N_DOMAINS=2`, `ADAPTER_RANK=4`, `MAX_DEC_POS=8`.

Loss composita: `ce_out + 1.0·phase_ce + 0.5·conf_bce` (pesi in `forward_train`).
Norma target di coerenza: init 8.0, EMA 0.99/0.01 (buffer `target_norm`).
Clip dei gradienti: 1.0 (in `train.py`).

### Generazione dei dati — `fsm_llm/data.py`

- **Logica**: budget di nodi interni `randint(1,5)`, profondità `randint(1,3)`,
  probabilità foglia 0.30, probabilità del connettivo `~` 0.25; assegnazione
  `p,q,r ∈ {0,1}` estratta a caso per ogni esempio.
- **Aritmetica**: `max_ops=5`, moduli `{3,5,7,11,13}`, operandi `0..99`,
  operazioni `+ - *`, catena annidata a sinistra.
- `K_TRAIN=8` vincola la schedule (`T_star + 2 ≤ 8`); domini: `("logica", "aritmetica")`.

### Non configurabile (per ora)

Ottimizzatore (Adam + CosineAnnealingLR), device (rilevato automaticamente: CUDA se
disponibile), vocabolario (character-level fisso in `vocab.py`), schema di quantizzazione
(finta, simmetrica per-esempio, in `state.py`).

## Qualità e riproducibilità

- **Test automatici** (`tests/`, pytest): invarianti del generatore dati
  (`T_star + 2 ≤ K_TRAIN`, lunghezza delle schedule, target di confidenza), copertura
  del vocabolario su tutti i caratteri generati, proprietà della quantizzazione finta
  (STE a gradiente identità, griglia a 256 livelli, rango) e della proiezione di
  coerenza (clamp 0.75–1.25), smoke forward/backward/generate del modello.
- **CI** (`.github/workflows/ci.yml`): test unitari + smoke di training (1 epoca) su
  CPU a ogni push.
- **Dipendenze e package**: `requirements.txt` dichiara le dipendenze di runtime
  (ambiente testato: Python 3.14 + torch 2.14; CUDA opzionale, fallback CPU verificato);
  `pyproject.toml` rende il pacchetto installabile (`pip install -e .`).
- **Versionamento**: repo git; `data/` e `checkpoints/` sono esclusi (`.gitignore`)
  perché rigenerabili con `run_step1.py`.
- **Varianza da seed**: i risultati sono riportati su 3 seed (1234, 42, 2024) come
  media ± deviazione; per ogni seed il test usa un set distinto (seed + 2).

## Risultati (media ± deviazione su 3 seed: 1234, 42, 2024)

Test n=3000 per seed, set distinto (seed + 2); training 20 epoche, 12k esempi,
batch 256, lr 4e-4. Val best loss: **0.568 ± 0.021** (epoch 20/20 su tutti i seed).

| K (budget passi) | Accuratezza | Logica | Aritmetica | T medio | halt | early T≤3 | routing |
|---|---|---|---|---|---|---|---|
| 1  | 0.097 ± 0.089 | 0.187 ± 0.167 | 0.008 ± 0.013 | 1.00 | 0.00 | 1.00 | 0.373 ± 0.220 |
| 2  | 0.237 ± 0.061 | 0.440 ± 0.117 | 0.034 ± 0.009 | 2.00 | 0.15 | 1.00 | 0.373 ± 0.220 |
| 4  | 0.426 ± 0.021 | 0.702 ± 0.071 | 0.150 ± 0.028 | 3.40 | 0.64 | 0.45 | 0.373 ± 0.220 |
| 8  | 0.497 ± 0.075 | 0.745 ± 0.077 | 0.250 ± 0.079 | 4.08 | 1.00 | 0.45 | 0.373 ± 0.220 |
| 16 | 0.497 ± 0.075 | 0.745 ± 0.077 | 0.250 ± 0.079 | 4.08 | 1.00 | 0.45 | 0.373 ± 0.220 |

K=16 non aggiunge nulla a K=8: il modello usa in media T≈4.1 passi e si arresta da
solo (halt 100%), quindi il budget 8 è già capiente.

> **Nota sul vocabolario.** I numeri precedenti (acc 0.455, aritmetica 0.129, routing
> 0.682; seed 1234 singolo) sono invalidati: il vocabolario non conteneva il trattino
> `-`, quindi le sottrazioni dell'aritmetica erano codificate `<UNK>` (fix in `7816ccc`,
> test di regressione in `tests/test_vocab.py`).

### Lettura onesta dei risultati

- **Il loop adattivo funziona ed è stabile tra i seed**: l'accuratezza scala con il
  budget K (0.10 → 0.50), T medio ≈ 4.1 su K=8, halt 100% e ~45% dei casi con T≤3:
  l'ACT impara a "spendere" passi solo dove serve, con deviazione standard minima.
- **Logica**: 0.745 ± 0.077 contro il 50% del caso — il modello apprende la semantica
  dei connettivi, ma non risolve in modo affidabile formule con annidamenti profondi;
  la varianza tra seed è tutta qui (0.659–0.808).
- **Aritmetica**: 0.250 ± 0.079, circa il doppio del livello del caso (1/7.7 ≈ 0.13)
  ma ancora il punto debole: con ~0.9M parametri il modello non calcola catene
  modulari a più cifre in modo esatto, e la varianza tra seed è alta (0.163–0.317).
  Ha imparato la distribuzione, non l'algoritmo — motivo dell'esperimento di
  distillazione (Binario 2).
- **Routing di dominio non appreso**: 0.373 ± 0.220, sotto il caso su un seed
  (0.119) e esattamente al caso sugli altri due (0.500). Il router non impara a
  distinguere i domini a questa scala; il sistema funziona comunque perché gli
  adapter LoRA partono dall'identità (SPEC §1, punto 3), quindi un routing errato
  è quasi inoffensivo. È un limite noto del prototipo, da affrontare in Step 2+.

Questi numeri sono il baseline del prototipo: la spec li supera con la distillazione
dallo Step 2 (teacher più grande → loss su stato/fasi/ponderazione) e con lo scale-up.

### Distillazione ridotta (Binario 2): risultato negativo

Per validare la premessa della roadmap prima dello scale-up (SPEC §5 Fase B) siamo
passati dallo studente FSM a un teacher Transformer seq2seq vanilla (~5M parametri,
val CE **0.605**) con loss `L_composita + β·KL(teacher || studente)`, β=1.0, seed
1234 (stessi dati e stesso test del baseline):

| Modello | Acc K=8 | Logica | Aritmetica |
|---|---|---|---|
| Baseline (seed 1234) | 0.411 | 0.659 | 0.163 |
| + distillazione (β=1.0) | 0.354 | 0.569 | 0.139 |

Il termine KL è convergito (12.1 → 0.04: lo studente ha replicato esattamente la
distribuzione del teacher), ma l'accuratezza non migliora. Diagnosi: il teacher
non era migliore dello studente (val CE 0.605 contro 0.566), quindi non c'era
conoscenza "scura" da trasferire — e il fix del vocabolario (`7816ccc`) aveva già
chiuso gran parte del gap sull'aritmetica che motivava la distillazione. Lezione:
la distillazione paga quando il teacher è sostanzialmente migliore o meglio
calibrato, o su task in cui il modello compatto è davvero limitato dai parametri;
da riprovare con teacher più forte, temperatura T>1 o task più duri. Codice:
`fsm_llm/teacher.py`, `fsm_llm/distill.py`; risultati:
`checkpoints/step2_kd_results.json`.

## Prossimi passi (roadmap della spec)

1. **Step 2 — Distillazione**: teacher e `L_KL` sono implementati (`fsm_llm/distill.py`);
   la validazione ridotta (Binario 2) ha dato esito negativo con teacher alla pari
   (vedi sopra). Da riprovare con teacher più forte, temperatura T>1 o task più duri;
   `L_state` e `L_ponder` restano rimandate.
2. Scale-up a ~7.5M parametri, BPE, quantizzazione vera (QAT) al posto della fake.
3. Task più duri (aritmetica con portamento, logica con quantificatori) e valutate
   l'early-exit vs. accuracy su curva K.

## Struttura

```
fsm_llm/
  vocab.py    vocabolario a caratteri
  data.py     generatori sintetici, schedule di fase, collate
  state.py    fake_quantize_int8, coherence_project
  model.py    encoder, router+adapter LoRA, transition core, FSM-LLM, ACT
  train.py    loop di training (Adam + cosine, grad clip, best-val ckpt)
  evaluate.py sweep su K, metriche per dominio, routing, ACT
  teacher.py  teacher Transformer per la distillazione ridotta (Binario 2)
  distill.py  loss L_KL e training dello studente distillato
tests/        test unitari (pytest): dati, vocabolario, quantizzazione, teacher, KL
run_step1.py  train + evaluate in un colpo
demo_predictions.py  esempi di previsione
pyproject.toml  metadati del pacchetto (installabile con pip install -e .)
requirements.txt  dipendenze di runtime
.github/workflows/ci.yml  CI: test + smoke di training su CPU
```