# FSM-LLM — Prototipo Simbolico (Step 1–2)

Implementazione dello **Step 1** e dello **Step 2** della roadmap in [`SPEC.md`](SPEC.md):
il loop ricorsivo a macchina a stati finiti in PyTorch, testato su dataset sintetici di
**logica proposizionale** e **aritmetica modulare** (più le varianti profonde e con
riporto dello Step 2).

- **Step 1** — prototipo con quantizzazione finta (fake quant INT8), ~0.9M parametri,
  vocabolario a caratteri, 2 domini. Risultati in [Step 1](#risultati--step-1-media--deviazione-su-3-seed-1234-42-2024).
- **Step 2** — scale-up a ~8M parametri, tokenizer **BPE** (256 token), **QAT reale**
  con export **INT8** (8.29MB, target SPEC < 10MB), distillazione da teacher più forte
  con `L_state`/`L_KL(T)`/`L_ponder`, 4 domini. Risultati in [Step 2](#risultati--step-2-media--deviazione-su-3-seed-1234-42-2024).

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
  selezionati dal `DomainRouter` (4 domini: logica, logica profonda, aritmetica,
  aritmetica con riporto);
- `Coerenza` — proiezione soft che richiama la norma del contesto verso un target mobile
  (EMA), per impedire drift del registro.

Il decoder (cross-attention sulla memoria dell'encoder + prefix token derivato da `S_T`)
genera la risposta in modo greedy; il training usa teacher forcing sulla fase e
feedback **discreto** (argmax staccato) nel loop FSM — niente teacher forcing sul loop ricorsivo.

**Dimensione**: 895.852 parametri (~0.90 MB in INT8) nella scala `piccolo` (Step 1);
7.956.747 parametri (~8.29 MB in INT8) nella scala `step2` (Step 2, target SPEC ~7.5M
e < 10MB su disco).

## Dati sintetici (v2, 4 domini)

Il generatore corrente (`DATA_VERSION = 2`) produce 4 domini bilanciati; i risultati
dello Step 1 riportati più sotto si riferiscono alla versione v1 a 2 domini.

- **Logica proposizionale** (`logica`): formule su `p,q,r` con `& | ~ >`, valutazione con
  assegnazione casuale `p,q,r ∈ {0,1}`; `T*` = numero di nodi interni dell'albero
  (passi minimi attesi). Budget nodi 1..5, profondità 1..3.
- **Logica profonda** (`logica_profonda`): come sopra ma con annidamenti più profondi
  (budget nodi 2..6, profondità fino a 5) — il dominio che ha motivato `L_state`.
- **Aritmetica modulare** (`aritmetica`): catene annidate a sinistra `(((a0 + a1) * a2) % m`,
  con `m ∈ {3,5,7,11,13}`; operandi 0..99; `T*` = numero di operazioni.
- **Aritmetica con riporto** (`aritmetica_portata`): somma/differenza multi-cifra
  **esatta** (senza modulo, valori 100..999) — il caso più duro, non risolto dal
  prototipo (vedi [Step 2](#risultati--step-2-media--deviazione-su-3-seed-1234-42-2024)).
- Schedule di fase: `[PARSE, DECOMPOSE] + [VERIFY]*(T*-1) + [SYNTHESIZE]`, lunghezza
  `T*+2 ≤ K_TRAIN = 8`; target di confidenza = 1 dagli ultimi `T*-1` passi in poi.

**Vocabolario**: a caratteri, 33 token (token speciali, marcatori dei 4 domini,
caratteri base); un test di regressione (`tests/test_vocab.py`) verifica che ogni
carattere dei dati generati sia coperto. Nello **Step 2** il vocabolario è **BPE**
(`fsm_llm/bpe.py`, asset `assets/bpe256.json`): 256 token, gli id 0–32 coincidono con
quelli del vocabolario a caratteri (i token condivisi codificano allo stesso modo),
compressione dell'input ~3.5x.

## Come eseguire

```powershell
pip install -r requirements.txt          # torch (CPU o CUDA); oppure: pip install -e .

# Step 1 — training piccolo/caratteri + valutazione (GPU, ~11 min su RTX con CUDA)
python run_step1.py                      # = train (20 epoch, 12k esempi) + evaluate

# Step 2 — pipeline completa (GPU, ~1h per seed):
#   BPE -> training step2+QAT -> distillazione (teacher forte, T=2) -> valutazione -> export INT8
python run_step2.py                      # seed 1234;  python run_step2.py 42  per altri seed

# oppure i singoli passi
python -m fsm_llm.train --scale step2 --tokenizer bpe --qat --epochs 25
python -m fsm_llm.distill --scale step2 --tokenizer bpe --qat --teacher forte --temperature 2.0
python -m fsm_llm.evaluate --ckpt checkpoints/step2.pt --ks 1 2 4 8 16
python -m fsm_llm.export_int8 --ckpt checkpoints/step2.pt --out checkpoints/step2_int8.pt

# previsioni di esempio e report HTML (apribile in un browser)
python demo_predictions.py --ckpt checkpoints/step2.pt --n 4
python report_predictions.py --ckpt checkpoints/step2.pt --out reports/predictions.html

# test unitari (dati, vocabolario/BPE, quantizzazione/QAT, teacher, distillazione, modello)
python -m pytest tests -v
```

I dataset sintetici sono cache-ati in `data/` (il nome include versione, n e seed);
per rigenerarli li cancellare. I checkpoint migliori per val-loss stanno in
`checkpoints/` (`step1.pt`, `step2.pt`, `step2_kd.pt`, ...).

## Configurazione

Il progetto è configurabile su due livelli: **flag CLI** (eseguibili a runtime) e
**costanti di modulo** (modificando i file sorgente).

### Training — `python -m fsm_llm.train`

| Flag | Default | Significato |
|---|---|---|
| `--scale` | `step2` | dimensione del modello: `piccolo` (~0.9M, Step 1) o `step2` (~8M, Step 2) |
| `--tokenizer` | `caratteri` | vocabolario: `caratteri` (33 token) o `bpe` (256 token) |
| `--bpe-path` | `assets/bpe256.json` | tokenizer BPE da usare con `--tokenizer bpe` |
| `--qat` | off | quantization-aware training (fake-quant INT8 dei pesi Linear, STE) |
| `--epochs` | 20 | numero di epoche (la pipeline Step 2 usa 25) |
| `--batch` | 64 | dimensione del batch |
| `--lr` | 3e-4 | learning rate (Adam + cosine) |
| `--seed` | 1234 | seed di dati, shuffle e init |
| `--train-n` | 12000 | esempi di training |
| `--val-n` | 1500 | esempi di validazione |
| `--k` | 8 (`K_TRAIN`) | budget di passi interni del loop FSM |
| `--out` | `checkpoints/step1.pt` o `step2.pt` | percorso del checkpoint (best val-loss), in base a `--scale` |

### Valutazione — `python -m fsm_llm.evaluate`

| Flag | Default | Significato |
|---|---|---|
| `--ckpt` | `checkpoints/step1.pt` | checkpoint da valutare |
| `--scale` | dal checkpoint | dimensione del modello (override) |
| `--tokenizer` | dal checkpoint | vocabolario (override) |
| `--bpe-path` | dal checkpoint | tokenizer BPE (override) |
| `--test-n` | 3000 | esempi di test (seed = seed del train + 2) |
| `--seed` | 1234 | seed del test |
| `--batch` | 256 | batch di inferenza |
| `--tau` | 0.5 | soglia di confidenza per l'early-exit |
| `--ks` | 1 2 4 8 16 | budget K da valutare (sweep) |
| `--out` | `checkpoints/step1_results.json` | JSON dei risultati (per dominio: acc, T medio, halt, routing) |

`demo_predictions.py` e `report_predictions.py` accettano `--ckpt`, `--n` (esempi per
dominio), `--k`, `--seed` e gli override `--scale/--tokenizer/--bpe-path`
(di default sono letti dagli args del checkpoint); `report_predictions.py` scrive
anche `--out` (HTML, default `reports/predictions.html`).
`run_step1.py` inoltra i flag al training dopo il separatore `--`
(es. `python run_step1.py -- --epochs 5`).

### Distillazione — `python -m fsm_llm.distill`

Loss dello studente: `L_composita + α·L_state + β·L_KL(T) + λ·L_ponder`, dove
`L_state` allinea gli stati interni allo studente con quelli del teacher (MSE),
`L_KL(T)` è la KL sulle logits con temperatura T e scaling T² (Hinton), `L_ponder`
è un surrogate del costo atteso `E[T]/k` per l'early-exit.

| Flag | Default | Significato |
|---|---|---|
| `--teacher` | `forte` | teacher: `base` (~5M, Transformer standard) o `forte` (~14M, più largo/profondo) |
| `--teacher-epochs` | 40 | epoche del teacher (se non riutilizzato) |
| `--teacher-lr` | 1e-3 | learning rate del teacher |
| `--teacher-ckpt` | `checkpoints/teacher_s{seed}_{teacher}.pt` | teacher da riutilizzare (altrimenti ne allena uno) |
| `--temperature` | 2.0 | temperatura T di L_KL (Hinton) |
| `--alpha-state` | 1.0 | peso α di L_state |
| `--beta` | 1.0 | peso β di L_KL |
| `--lam-ponder` | 0.05 | peso λ di L_ponder |
| `--scale` | `step2` | dimensione dello studente |
| `--tokenizer` | `caratteri` | vocabolario studente/teacher |
| `--qat` | off | QAT sullo studente (fake-quant INT8, STE) |
| `--epochs` | 20 | epoche dello studente (la pipeline Step 2 usa 20) |
| `--out` | `checkpoints/{scale}_kd.pt` | checkpoint dello studente (best val-loss pura) |

Gli altri flag (`--seed`, `--batch`, `--lr`, `--train-n`, `--val-n`, `--k`) coincidono
con quelli del training standard. Nota: il teacher viene allenato *dallo scratch* su
questi dati (la distillazione Step 1 da teacher alla pari era negativa, vedi sotto);
il checkpoint del teacher viene riusato tra run con lo stesso seed se già presente.

### Export INT8 — `python -m fsm_llm.export_int8`

| Flag | Default | Significato |
|---|---|---|
| `--ckpt` | `checkpoints/step2.pt` | checkpoint fp32 da quantizzare |
| `--out` | `checkpoints/{nome}_int8.pt` | checkpoint quantizzato (stessa architettura, pesi Linear/Embedding/GRU in `torch.int8` + scala per canale-uscita) |
| `--n-sample` | 512 | esempi del test per la verifica di qualità |
| `--seed` | 1234 | seed della verifica |
| `--batch` | 64 | batch della verifica |

La verifica stampa dimensione su disco, parametro quantizzato, max |diff-logit|,
argmax agreement e accuratezza fp32 → int8 (teacher-forcing).

### Pipeline Step 2 — `python run_step2.py [seed]`

Esegue in ordine (ogni passo in un processo separato, seed posizionale default 1234):
BPE → training `step2`+QAT (25 epoche) → distillazione dal teacher forte (T=2,
20 epoche) → valutazione baseline e KD → export INT8. Con seed ≠ 1234 i file hanno
suffisso `_s{seed}`. Risultati consolidati in `checkpoints/step2_results.json`,
`checkpoints/step2_kd_results.json` (e i corrispondenti `_s{seed}`).

### Tokenizer BPE — `python -m fsm_llm.bpe`

Allena il BPE sul training set e scrive `assets/bpe256.json` (256 token, id 0–32
condivisi con il vocabolario a caratteri). Asset già committato: non serve rigenerarlo
per riprodurre i risultati.

### Costanti di architettura — `fsm_llm/model.py`

Le costanti stanno in `ModelConfig` (testa di `model.py`) e nelle due scale `SCALES`:

| | `piccolo` (Step 1) | `step2` (Step 2) |
|---|---|---|
| `d_model` / `d_state` | 128 / 64 | 384 / 128 |
| `n_heads` / `d_ff` | 4 / 256 | 6 / 768 |
| `n_core_layers` / `n_dec_layers` | 2 / 2 | 2 / 2 |
| parametri (vocab 33) | 895.852 | 7.956.747 |

Comuni alle due scale: `N_PHASES=6`, `N_DOMAINS=4`, `ADAPTER_RANK=4`, `MAX_DEC_POS=8`.

Loss composita: `ce_out + 1.0·phase_ce + 0.5·conf_bce + route_weight·route_ce`
(`route_weight=1.0`: supervisione diretta del router, SPEC §2.1; i pesi stanno in
`forward_train`). Norma target di coerenza: init 8.0, EMA 0.99/0.01 (buffer
`target_norm`, aggiornato solo in training per rendere evaluation/export
deterministici). Clip dei gradienti: 1.0 (in `train.py`).

Teacher (SPEC §5): `fsm_llm/teacher.py` con `TEACHER_SCALES` — `base` (~5M,
d=256, 4 enc + 2 dec layer) e `forte` (~14M, d=384, 6 enc + 3 dec layer).

### Generazione dei dati — `fsm_llm/data.py`

- **Logica** (`logica`): budget di nodi interni `randint(1,5)`, profondità
  `randint(1,3)`, probabilità foglia 0.30, probabilità del connettivo `~` 0.25;
  assegnazione `p,q,r ∈ {0,1}` estratta a caso per ogni esempio.
- **Logica profonda** (`logica_profonda`): budget `randint(2,6)`, profondità
  `randint(2,5)` (T_star ≤ 6, quindi S ≤ 8).
- **Aritmetica modulare** (`aritmetica`): `max_ops=5`, moduli `{3,5,7,11,13}`,
  operandi `0..99`, operazioni `+ - *`, catena annidata a sinistra con riduzione
  mod a ogni passo.
- **Aritmetica con riporto** (`aritmetica_portata`): somma/differenza multi-cifra
  esatta (senza modulo), `n_ops ∈ {1,2}`, valori iniziali `100..999`, operandi
  `10..999`, `T_star = n_ops + 1`.
- `K_TRAIN=8` vincola la schedule (`T_star + 2 ≤ 8`); domini bilanciati
  `("logica", "logica_profonda", "aritmetica", "aritmetica_portata")`
  (`DATA_VERSION=2`: la cache in `data/` include la versione, quindi le cache v1
  non vengono ricaricate per errore).

### Non configurabile (per ora)

Ottimizzatore (Adam + CosineAnnealingLR), device (rilevato automaticamente: CUDA se
disponibile), vocabolario (character-level fisso in `vocab.py`, più l'asset BPE
`assets/bpe256.json`), schema di quantizzazione (finta simmetrica per-esempio in
`state.py`; QAT/export INT8 in `qat.py` ed `export_int8.py`).

## Qualità e riproducibilità

- **Test automatici** (`tests/`, pytest): invarianti del generatore dati
  (`T_star + 2 ≤ K_TRAIN`, lunghezza delle schedule, target di confidenza), copertura
  del vocabolario su tutti i caratteri generati, proprietà del BPE (roundtrip, id
  0–32 compatibili col vocabolario a caratteri), proprietà della quantizzazione finta
  (STE a gradiente identità, griglia a 256 livelli, rango) e della proiezione di
  coerenza (clamp 0.75–1.25), roundtrip QAT/export INT8 (pesi GRU/Linear quantizzati,
  adapter/bias in fp32, bound d'errore), temperatura KL e costo ponderato, smoke
  forward/backward/generate del modello (inclusa la regressione del prefisso con k=1).
- **CI** (`.github/workflows/ci.yml`): test unitari + smoke di training (1 epoca) su
  CPU a ogni push.
- **Dipendenze e package**: `requirements.txt` dichiara le dipendenze di runtime
  (ambiente testato: Python 3.14 + torch 2.14; CUDA opzionale, fallback CPU verificato);
  `pyproject.toml` rende il pacchetto installabile (`pip install -e .`).
- **Versionamento**: repo git con tag di release (`v0.1.0`, `v0.2.0`); `data/` e
  `checkpoints/` sono esclusi (`.gitignore`) perché rigenerabili con `run_step1.py`
  e `run_step2.py`; l'asset BPE `assets/bpe256.json` invece è committato (ed è
  rigenerabile con `python -m fsm_llm.bpe`).
- **Varianza da seed**: i risultati sono riportati su 3 seed (1234, 42, 2024) come
  media ± deviazione; per ogni seed il test usa un set distinto (seed + 2).

## Risultati — Step 1 (media ± deviazione su 3 seed: 1234, 42, 2024)

Test n=3000 per seed, set distinto (seed + 2); training 20 epoche, 12k esempi,
batch 256, lr 4e-4. Val best loss: **0.568 ± 0.021** (epoch 20/20 su tutti i seed).

> **Nota riproducibilità.** Questi numeri si riferiscono al dataset v1 (2 domini) e al
> vocabolario a 31 token (894.312 parametri). Il codice corrente genera il dataset v2
> (4 domini) con vocabolario a 33 token: rilanciando `run_step1.py` oggi si ottengono
> numeri diversi (4 domini, incluso `aritmetica_portata` ≈ 0). Lo Step 2 va in
> [apposita sezione](#risultati--step-2-media--deviazione-su-3-seed-1234-42-2024).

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
- **Routing di dominio non appreso** (Step 1): 0.373 ± 0.220, sotto il caso su un seed
  (0.119) e esattamente al caso sugli altri due (0.500). Il router non impara a
  distinguere i domini a questa scala; il sistema funziona comunque perché gli
  adapter LoRA partono dall'identità (SPEC §1, punto 3), quindi un routing errato
  è quasi inoffensivo. Limite noto del prototipo, **risolto in Step 2**
  (supervisione diretta `route_ce` + 4 domini: routing 1.000, vedi sotto).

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
`fsm_llm/teacher.py`, `fsm_llm/distill.py`; i numeri sono quelli della tabella sopra
(run fatto col codice dell'allora Step 1, non conservato come JSON; il teacher base
riutilizzabile è `checkpoints/teacher_s1234.pt`).

## Risultati — Step 2 (media ± deviazione su 3 seed: 1234, 42, 2024)

Setup: dataset v2 (4 domini, 12k esempi di training, 1.5k di validazione), tokenizer
BPE 256 token (compressione ~3.5x sui caratteri), modello `step2` (7.956.747
parametri) con QAT attivo (fake-quant INT8 dei Linear, STE), training 25 epoche.
Distillazione dal teacher forte (14.308.096 parametri, 40 epoche, pesi dell'ultima
epoca; T=2, α=1, β=1, λ=0.05, 20 epoche sullo studente). Test n=3000 per seed con set
distinto (seed + 2); pipeline completa: `python run_step2.py <seed>`.

Val best loss (pura, confrontabile): baseline **1.242 ± 0.037**, KD **1.427 ± 0.011**
(epoca 7–9 su tutti i seed: l'overfit arriva presto e la selezione best-val è
essenziale; il valore più alto della KD è atteso — la loss composita con i termini di
distillazione regularizza lo studente verso il teacher).

### Baseline (training standard + QAT)

| K (budget passi) | Accuratezza | Logica | Logica prof. | Aritmetica | Portata | T medio | halt | routing |
|---|---|---|---|---|---|---|---|---|
| 1  | 0.053 ± 0.074 | 0.110 ± 0.155 | 0.100 ± 0.142 | 0.000 ± 0.000 | 0.000 ± 0.000 | 1.00 | 0.00 | 1.000 |
| 2  | 0.284 ± 0.017 | 0.697 ± 0.055 | 0.420 ± 0.029 | 0.018 ± 0.018 | 0.000 ± 0.000 | 2.00 | 0.16 | 1.000 |
| 4  | 0.501 ± 0.006 | 0.946 ± 0.007 | 0.852 ± 0.009 | 0.203 ± 0.029 | 0.003 ± 0.001 | 3.52 | 0.60 | 1.000 |
| 8  | 0.525 ± 0.004 | 0.949 ± 0.007 | 0.876 ± 0.010 | 0.273 ± 0.024 | 0.001 ± 0.001 | 4.13 | 1.00 | 1.000 |
| 16 | 0.525 ± 0.004 | 0.949 ± 0.007 | 0.876 ± 0.010 | 0.273 ± 0.024 | 0.001 ± 0.001 | 4.13 | 1.00 | 1.000 |

### Distillazione dal teacher forte (T=2, L_state + L_KL + L_ponder)

| K (budget passi) | Accuratezza | Logica | Logica prof. | Aritmetica | Portata | T medio | halt | routing |
|---|---|---|---|---|---|---|---|---|
| 1  | 0.215 ± 0.080 | 0.496 ± 0.206 | 0.362 ± 0.117 | 0.001 ± 0.001 | 0.000 ± 0.000 | 1.00 | 0.00 | 1.000 |
| 2  | 0.454 ± 0.038 | 0.875 ± 0.027 | 0.783 ± 0.050 | 0.155 ± 0.077 | 0.002 ± 0.002 | 2.00 | 0.16 | 1.000 |
| 4  | 0.514 ± 0.006 | 0.929 ± 0.021 | 0.864 ± 0.014 | 0.259 ± 0.032 | 0.002 ± 0.002 | 3.51 | 0.60 | 1.000 |
| 8  | 0.513 ± 0.002 | 0.928 ± 0.020 | 0.865 ± 0.010 | 0.259 ± 0.022 | 0.001 ± 0.001 | 4.11 | 1.00 | 1.000 |
| 16 | 0.513 ± 0.002 | 0.928 ± 0.020 | 0.865 ± 0.010 | 0.259 ± 0.022 | 0.001 ± 0.001 | 4.11 | 1.00 | 1.000 |

### Export INT8

Ogni checkpoint fp32 (31.8 MB) viene quantizzato post-hoc (Linear/Embedding/GRU,
scale per canale-uscita): **8.29 MB su disco** (−74%). Su 512 esempi di test:
argmax agreement 0.984 / 0.984 / 0.987 (seed 1234 / 42 / 2024) e accuratezza
teacher-forcing invariata (0.408 → 0.408, 0.473 → 0.474, 0.412 → 0.413);
max |diff-logit| ≤ 1.64.

### Lettura onesta dei risultati

- **Routing di dominio: risolto.** 1.000 ± 0.000 su tutti i seed e tutti i K (Step 1:
  0.373 ± 0.220). La supervisione diretta (`route_ce`, SPEC §2.1) più i 4 domini
  rendono il router banalmente imparabile; resta da vedere se regge su domini più
  confondibili (Step 3).
- **Scale-up + BPE + QAT alzano e stabilizzano il picco**: a K=8 l'accuratezza passa
  da 0.497 ± 0.075 (Step 1) a 0.525 ± 0.004, con varianza tra seed quasi azzerata.
  Attenzione al confronto: i dataset sono diversi (v2 ha 4 domini, incluso
  `aritmetica_portata` ≈ 0 che abbassa la media globale), quindi il confronto globale
  è solo indicativo. Dentro il v2: `logica` 0.949 e `logica_profonda` 0.876 (la
  semantica dei connettivi e degli annidamenti è sostanzialmente appresa),
  `aritmetica` 0.273 (in crescita ma ancora lontana dall'esattezza),
  `aritmetica_portata` 0.001 (limite aperto, vedi sotto).
- **La distillazione paga sul low-budget, non sul picco**: a K=1 l'accuratezza va da
  0.053 a 0.215 e a K=2 da 0.284 a 0.454; a K=4 le due curve sono sovrapponibili
  (0.501 vs 0.514) e a K=8 la KD resta leggermente sotto il baseline (0.513 vs
  0.525). A differenza del Binario 2 (teacher alla pari, risultato negativo), qui il
  teacher forte cambia il comportamento del loop compatto. Meccanismo, con onestà:
  il teacher viene salvato all'ultima delle 40 epoche (val CE ~5.4, molto overfit:
  sui due seed misurati il best-val era ~2.0–2.2, alle epoche 7–12) e la sua fit
  pointwise resta peggio
  di quella dello studente (1.242) — la conoscenza trasferita non è un fit migliore,
  ma un bias induttivo diverso: L_state allinea gli stati interni del modello
  compatto a quelli del teacher e L_ponder preme su E[T]; insieme orientano il loop
  verso l'uso di meno passi, esattamente ciò che misurano K=1 e K=2. Il picco a K=8
  ha bisogno di capacità, non di distillazione.
- **Early-exit stabile**: T medio ≈ 4.1 su K=8, halt 100%, ~33% dei casi con T ≤ 3;
  K=16 non aggiunge nulla (come nello Step 1).
- **Overfitting dopo l'epoca ~7–9** sia nel baseline sia nel teacher (val in
  crescita mentre il train crolla): la selezione best-val salva il checkpoint giusto,
  ma regularizzazione o più dati migliorerebbero il picco.

## Prossimi passi (roadmap della spec)

1. **Step 3 — Sistema a plugin** (SPEC §7): caricamento dinamico degli adapter φ_d e
   del router come componenti scaricabili a parte. Il router di dominio è già appreso
   (routing 1.000 in Step 2), ma gli adapter sono ancora fissi nel checkpoint.
2. **Step 4 — Esportazione edge** (SPEC §7): compilare il grafo di transizione in
   formato statico (ONNX / C++ puro) per inferenza deterministica a memoria costante.
   L'export INT8 (< 10MB) è il primo mattone; manca la forma statica/ONNX.
3. **Limiti aperti del prototipo** (dai risultati Step 2, vedi sopra):
   - `aritmetica_portata` ≈ 0.001: il modello non impara la catena di riporti su
     numeri a 3 cifre; serve o più capacità o una rappresentazione diversa (es.
     token per cifra con posizione).
   - Overfitting marcato dopo l'epoca ~7–9 (sia baseline che teacher): la selezione
     best-val salva il checkpoint giusto, ma regularizzazione/dati aggiuntivi
     migliorerebbero il picco.
   - La KD migliora il low-budget (K=1, K=2) ma il picco a K=8 resta alla pari del
     baseline: la curva early-exit va misurata in modo più sistematico (K variabile,
     τ diverso) prima di estendere le conclusioni su task reali. Vale anche la pena
     distillare dal best-val del teacher invece che dall'ultima epoca (oggi
     `train_teacher` salva i pesi finali, molto overfit).

## Licenza

**Nessuna licenza**: al momento tutti i diritti sono riservati. La scelta della
licenza è rimandata (vedi anche `pyproject.toml` e `CHANGELOG.md`); fino all'aggiunta
di un file `LICENSE`, né il codice né i dataset né i checkpoint possono essere
usati, copiati, modificati o distribuiti oltre a quanto concesso dalla legge sul
copyright applicabile.

## Struttura

```
fsm_llm/
  vocab.py       vocabolario a caratteri (33 token, Step 1)
  bpe.py         tokenizer BPE (256 token, id 0-32 compatibili col vocabolario)
  data.py        generatori sintetici v2 (4 domini), schedule di fase, collate
  state.py       fake_quantize_int8, coherence_project
  qat.py         QAT: FakeQuantLinear (STE) + appoggio al training
  model.py       encoder, router+adapter LoRA, transition core, FSM-LLM, ACT
  teacher.py     teacher Transformer (base ~5M / forte ~14M)
  train.py       loop di training (Adam + cosine, grad clip, best-val ckpt, QAT)
  distill.py     distillazione: L_state + L_KL(T) + L_ponder
  evaluate.py    sweep su K, metriche per dominio, routing, ACT
  export_int8.py export INT8 reale (Linear/Embedding/GRU) + verifica di qualità
tests/           test unitari (pytest): dati, vocabolario, BPE, quant/QAT, teacher, distill, modello
assets/
  bpe256.json    tokenizer BPE committato (256 token, compressione ~3.5x)
reports/
  predictions.html  report HTML delle previsioni (generato da report_predictions.py)
run_step1.py     Step 1: train (piccolo/caratteri) + evaluate
run_step2.py     Step 2: BPE + train (step2/QAT) + distill (forte, T=2) + evaluate + export INT8
demo_predictions.py      esempi di previsione (4 domini)
report_predictions.py    report HTML delle previsioni
pyproject.toml   metadati del pacchetto (installabile con pip install -e .)
requirements.txt dipendenze di runtime
CHANGELOG.md     note di release (v0.1.0, v0.2.0)
.github/workflows/ci.yml  CI: test + smoke di training su CPU
```