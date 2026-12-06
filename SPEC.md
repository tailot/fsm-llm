# Specifica Architetturale: Micro-LLM a Stati Finiti Multipasso (FSM-LLM)

**Versione:** 1.0
**Obiettivo:** Definire un modello linguistico ultra-compatto basato su transizioni di stato discrete, capace di ragionamento iterativo (multipasso) su più domini ed estendibile incrementalmente tramite distillazione della conoscenza (*Knowledge Distillation*).

---

## 1. Panoramica e Principi Fondamentali

Un modello puramente a stati finiti classico (DFA/NFA) manca di memoria di lavoro dinamica; d'altra parte, un Transformer denso standard ha costi computazionali e di memoria incompatibili con un'impronta minimale. L'architettura **FSM-LLM** risolve il problema disaccoppiando:

1. **Il Nucleo di Controllo (Transition Engine):** Una micro-rete neurale ricorrente/ricorsiva con stato quantizzato (es. `INT8` / `INT4`) che agisce da funzione di transizione $\delta$.
2. **Il Registro di Stato Esplicito ($S_t$):** Uno spazio di memoria fissa e strutturata che evolve lungo un massimo di $K$ passi interni prima di produrre output.
3. **La Memoria Modulare di Dominio ($M_d$):** Adapter leggeri (LoRA/IA3) o tabelle associative chiave-valore innestabili a caldo per aggiungere nuovi ambiti senza alterare il nucleo centrale.

---

## 2. Formalizzazione Matematica

### 2.1 Spazio degli Stati e Input
Sia $X = (x_1, x_2, \dots, x_n)$ la sequenza di token in ingresso codificata tramite un vocabolario compatto $V$ (es. $|V| = 4096$ o $8192$ subword BPE ottimizzati).

Ad ogni passo interno $t \in \{1, \dots, K\}$, il sistema mantiene uno **Stato Finito Discreto** $S_t \in \mathcal{S}$, composto da quattro sotto-registri a dimensione fissa:

$$S_t = [R_{\text{fase}}, R_{\text{dominio}}, R_{\text{contesto}}, R_{\text{confidenza}}]$$

Dove:
* **$R_{\text{fase}} \in \{0, \dots, P-1\}$**: Stato del flusso logico (es. `0: PARSE`, `1: DECOMPOSE`, `2: HYPOTHESIZE`, `3: VERIFY`, `4: SYNTHESIZE`, `5: HALT`).
* **$R_{\text{dominio}} \in \Delta^{D}$**: Distribuzione sparsa (top-$k$ routing) sugli adapter di dominio attivi (es. Logica, Matematica, Codice, Linguaggio Generale).
* **$R_{\text{contesto}} \in \mathbb{Z}_q^{d_s}$**: Vettore latente quantizzato a $q$ livelli (es. $d_s = 128$ o $256$, $q = 256$ in `INT8`) che funge da *scratchpad* compresso.
* **$R_{\text{confidenza}} \in [0, 1]$**: Scalare che determina la probabilità di arresto anticipato (*Adaptive Computation Time*).

### 2.2 Funzione di Transizione Multipasso
Ad ogni iterazione $t$, il nucleo di transizione $f_\theta$ (con parametri $\theta$ congelati o fortemente regolarizzati) combinato con l'adapter di dominio selezionato $\phi_d$ calcola:

$$(S_{t}, z_t, h_t) = f_{\theta, \phi_d}(E(X), S_{t-1})$$

* $E(X)$: Rappresentazione compressa dell'input (tramite *Cross-Attention* leggera a singola testa o *State Space Model* lineare).
* $z_t$: Token o simbolo intermedio opzionale emesso nello *scratchpad* esterno.
* $h_t \in \{0, 1\}$: Segnale binario di arresto (`HALT`). Il ciclo termina quando $h_t = 1$ oppure $t = K$.

### 2.3 Generazione dell'Output Finale
Una volta raggiunto lo stato terminale $S_T$ (con $T \le K$), un decodificatore leggero $g_\psi$ genera la sequenza di uscita $Y = (y_1, \dots, y_m)$ condizionata unicamente a $S_T$ e all'input $X$:

$$P(Y \mid X, S_T) = \prod_{j=1}^{m} g_\psi(y_j \mid y_{<j}, S_T, E(X))$$

---

## 3. Architettura dei Componenti

### 3.1 Dimensionamento Target ("Ultra-Small Footprint")
Per garantire esecuzione su CPU, microcontrollori avanzati o edge device con latenza minima:

| Componente | Architettura Consigliata | Dimensione Target | Precisione |
| :--- | :--- | :--- | :--- |
| **Tokenizer & Embedding** | BPE condiviso + Factorized Embedding | ~1.5M parametri | `INT8` |
| **Encoder Input ($E$)** | 2 layer Mamba / GRU bidirezionale | ~2.0M parametri | `INT8` |
| **Transition Core ($f_\theta$)** | 2 layer Transformer ricorsivi (pesi condivisi tra i passi $t$) | ~3.5M parametri | `INT4` / `INT8` |
| **Domain Adapter ($\phi_d$)** | Rank-4 LoRA + Router lineare | ~0.2M per dominio | `INT8` |
| **Output Head ($g_\psi$)** | Tied weights con Embedding | ~0.5M parametri | `INT8` |
| **Totale Modello Base** | — | **~7.5M parametri** | **< 10 MB su disco** |

> **Nota chiave:** La condivisione dei pesi (*weight tying*) lungo l'asse temporale $t = 1 \dots K$ consente al modello di eseguire fino a $K=16$ passi di profondità logica mantenendo il costo in memoria di soli 2 layer fisici.

---

## 4. Pipeline di Ragionamento Multipasso

Il ciclo di inferenza segue una macchina a stati deterministica guidata dai pesi appresi:

```text
[INPUT X]
   │
   ▼
(t = 0) Inizializzazione S_0 (Fase: PARSE, Confidenza: 0.0)
   │
   ▼
┌──────────────────────────────────────────────────────────┐
│ CICLO DI TRANSIZIONE (t = 1 ... K)                       │
│                                                          │
│  1. Routing Dominio: seleziona top-1/top-2 adapter phi_d │
│  2. Aggiornamento Stato: S_t = Quantize(f(E(X), S_{t-1}))│
│  3. Controllo Coerenza: verifica vincoli in R_contesto   │
│  4. Valutazione Stop: se R_confidenza > tau -> HALT=1    │
└──────────────────────────────────────────────────────────┘
   │ (HALT == 1 o t == K)
   ▼
[DECODER g_psi(S_T)] ──► [OUTPUT FINALE Y]
```

### Meccanismi di Versatilità Multi-Ambito
1. **Astrazione delle Primitive Logiche:** Il nucleo $f_\theta$ viene addestrato esclusivamente su operazioni universali (confronto, negazione, sequenziamento, sostituzione di variabili, scomposizione in sottoproblemi).
2. **Specializzazione tramite Adapter ($\phi_d$):** La semantica specifica del dominio (sintassi Python, regole algebriche, fatti storici, grammatica) risiede negli adapter. Se una query richiede due ambiti (es. *scrivere codice per risolvere un'equazione*), il router attiva una combinazione lineare pesata dei due adapter.

---

## 5. Protocollo di Ampliamento per Distillazione

Per insegnare un nuovo ambito $D_{\text{new}}$ senza degradare le capacità esistenti (*Catastrophic Forgetting*):

### Fase A: Generazione delle Tracce dal Teacher
Un modello *Teacher* di grandi dimensioni (es. 70B+ parametri) viene interrogato con un prompt strutturato che impone la scomposizione in stati discreti compatibili con $K$ passi:
* Input: $X$
* Traccia intermedia compressa: $\tau^* = (s^*_1, s^*_2, \dots, s^*_T)$
* Output finale: $Y^*$

### Fase B: Funzione di Loss Composita
Durante l'addestramento del nuovo adapter $\phi_{\text{new}}$ (con il nucleo $\theta$ congelato o aggiornato con learning rate $10^{-5}$), si minimizza:

$$\mathcal{L}_{\text{tot}} = \alpha \mathcal{L}_{\text{CE}}(Y, Y^*) + \beta \mathcal{L}_{\text{state}}(S_{1:T}, \tau^*) + \gamma \mathcal{L}_{\text{KL}}(P_{\text{student}}, P_{\text{teacher}}) + \lambda \mathcal{L}_{\text{ponder}}(T)$$

Dove:
* $\mathcal{L}_{\text{CE}}$: Cross-Entropy sull'output finale.
* $\mathcal{L}_{\text{state}}$: Errore quadratico medio (MSE) / Cosine distance tra gli stati quantizzati dello student e gli stati compressi del teacher.
* $\mathcal{L}_{\text{KL}}$: Divergenza di Kullback-Leibler sui logit di uscita (con temperatura $T_{\text{distill}} = 2.0$).
* $\mathcal{L}_{\text{ponder}} = \mathbb{E}[T]$: Penalità sul numero di passi impiegati per incentivare l'arresto anticipato nei casi semplici.

### Fase C: Quantization-Aware Distillation (QAD) & Pruning
Al termine della distillazione del nuovo modulo:
1. Si applica **Straight-Through Estimator (STE)** per simulare la quantizzazione `INT8` dello stato $S_t$.
2. Si rimuovono i pesi dell'adapter sotto una soglia di magnitudine $\epsilon$ (*Structured Pruning*), mantenendo il nuovo modulo sotto i **200 KB**.

---

## 6. Protocollo di Valutazione e Metriche

Per validare ogni versione del modello e ogni nuovo dominio aggiunto:

1. **Reasoning Accuracy vs. Step Budget ($K$):** Misurare l'accuratezza variando $K \in \{1, 2, 4, 8, 16\}$. Un modello ben addestrato deve mostrare un guadagno monotono al crescere di $K$ sui problemi complessi.
2. **Zero-Forgetting Retention:** Verificare che l'accuratezza sui domini precedenti $D_1 \dots D_{k-1}$ non scenda oltre lo $0.5\%$ dopo l'innesto di $D_k$.
3. **Efficienza Computazionale:**
   * Latenza media per token (< 5 ms su CPU single-thread).
   * Tasso di *Early Exit* (> 60% delle query semplici risolte con $T \le 3$).

---

## 7. Roadmap Implementativa Consigliata

1. **Step 1 (Prototipo Simbolico):** Implementare il loop ricorsivo in PyTorch con quantizzazione finta (*fake quantization*) su un dataset sintetico di logica proposizionale e aritmetica modulare.
2. **Step 2 (Pre-training del Nucleo $\theta$):** Distillare le primitive di ragionamento da un modello teacher su 50k tracce multi-dominio bilanciate.
3. **Step 3 (Sistema a Plugin):** Implementare il caricamento dinamico degli adapter $\phi_d$ e il router di dominio.
4. **Step 4 (Esportazione Edge):** Compilare il grafo di transizione in formato statico (ONNX / C++ puro senza dipendenze) per inferenza deterministica a memoria costante $O(1)$.