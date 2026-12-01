# Deep Delve — Documento di progetto

> Progetto parallelo a **nodeDwarves**. Una miniera 2D popolata da nani guidati da piccole reti neurali scritte da zero, che evolvono generazione dopo generazione. Il "cervello" di ogni nano è visibile in tempo reale.

---

## 1. Obiettivi

**Obiettivo principale:** capire a fondo come funzionano le reti neurali costruendole da zero e applicandole a un contesto di gioco nel mondo nanico.

Obiettivi concreti:
- implementare una rete neurale feed-forward **senza librerie di ML** (forward, backprop, gradient descent)
- usarla come cervello di agenti di gioco addestrati con **neuroevoluzione**
- **visualizzare** il comportamento interno della rete mentre l'agente agisce
- avere una base estendibile (memoria, NEAT, imitation learning, multi-agente)

**Non-obiettivi (per ora):**
- grafica curata: canvas 2D con tile semplici è sufficiente
- prestazioni estreme o uso della GPU
- compatibilità con framework ML esterni (TensorFlow.js, ecc.)

---

## 2. Stack tecnico

| Ambito | Scelta |
|---|---|
| Linguaggio | TypeScript (strict) |
| Build / dev server | Vite |
| Test | Vitest |
| Rendering | Canvas 2D |
| Simulazione veloce | Web Worker (modalità "turbo" senza rendering) e script Node 24 (`npm run train`, TypeScript eseguito senza build) |
| Casualità | RNG con seed **mulberry32**: **ogni run deve essere riproducibile** |
| Numeri | `Float64Array` per pesi e genoma (il gradient check in Float32 non regge le tolleranze) |
| Dipendenze ML | nessuna |

**Riuso da nodeDwarves (analisi fatta):** nodeDwarves è un simulatore in JavaScript CommonJS con rendering **ASCII nel terminale** e training PPO in Python. Non ha canvas né tile grafiche (`assets/` contiene solo screenshot). I progetti restano **separati, senza dipendenze condivise**. Si portano in TypeScript solo pochi pezzi, ognuno con un commento sull'origine:

| Pezzo | Origine in nodeDwarves | Uso qui |
|---|---|---|
| RNG mulberry32 con stato serializzabile | `src/session_random.js` | `src/rng.ts` (fase 0) |
| `fractalNoise` / `smoothValueNoise` (value noise) | `src/state/terrain.js` | `src/world/mapgen.ts` (fase 1) |
| hash FNV-1a per derivare i seed | `src/simulation/landmarks.js` | `src/rng.ts` (`deriveSeed`) |
| glifi/palette CP437 | `config.json` → `symbols` | solo ispirazione per i colori delle tile |

Non si riusano il renderer (terminale), il formato mappe (biomi, griglie di stringhe), lo stato di gioco e il training PPO.

---

## 3. Il mondo

### 3.1 Griglia
- dimensione iniziale: **40 × 30** celle
- generazione procedurale da seed; **ogni generazione usa una mappa nuova**, così i nani imparano a scavare e non a memorizzare una mappa

### 3.2 Tipi di cella

| Tipo | Attraversabile | Costo scavo (energia) | Effetto |
|---|---|---|---|
| `EMPTY` (vuoto) | sì | 0 | costo movimento base |
| `DIRT` (terra) | dopo scavo | 2 | diventa `EMPTY` |
| `ROCK` (roccia) | dopo scavo | 6 | diventa `EMPTY` |
| `BEDROCK` (bordo) | no | — | invalicabile |
| `GOLD` (oro) | dopo scavo | 3 | +1 oro, diventa `EMPTY` |
| `MUSHROOM` (fungo) | sì | 0 | +energia, scompare |

Più avanti (fase 4): `WATER` (rallenta o annega), `UNSTABLE` (crollo dopo N tick se scavato sotto).

Vista **dall'alto**, senza gravità (vedi §9).

### 3.3 Regole del tick
1. ogni nano legge i sensori e calcola l'azione
2. l'azione viene applicata:
   - destinazione attraversabile (`EMPTY`, `MUSHROOM`) → il nano si sposta; su un fungo lo mangia (+`MUSHROOM_ENERGY`) e la cella diventa `EMPTY`
   - destinazione scavabile (`DIRT`, `ROCK`, `GOLD`) → il nano **scava e resta fermo**; la cella diventa `EMPTY` (con `GOLD` +1 oro). Per avanzare in un tunnel servono quindi 2 tick per cella
   - destinazione `BEDROCK` → nessun effetto (conta come tick fermo)
   - `IDLE` → nessun effetto
3. si scala l'energia: `TICK_COST` + costo di scavo della cella (se ha scavato)
4. un nano con energia ≤ 0 è eliminato dalla simulazione
5. la valutazione termina dopo `MAX_TICKS` o quando non resta nessun nano vivo

**Tick fermo** (per `IDLE_PENALTY`): un tick in cui il nano non si è spostato **e** non ha scavato.

### 3.4 Generazione della mappa
- bordo di `BEDROCK` largo 1 cella
- interno: value noise frattale (portato da nodeDwarves) decide tra `EMPTY` (gallerie), `DIRT` e `ROCK`, con soglie in `config.ts`
- `GOLD` e `MUSHROOM` sparsi con densità `GOLD_DENSITY` e `MUSHROOM_DENSITY`, con un minimo garantito (`MIN_GOLD`, `MIN_MUSHROOMS`)
- partenza: centro della mappa, sempre in una piccola caverna `EMPTY` 3×3
- stessa mappa (stesso seed) per tutti gli individui di una generazione, così la fitness è confrontabile

Nella fase 2 ogni nano viene valutato **da solo** sulla propria copia della mappa, per una fitness pulita. La competizione nella stessa miniera arriva nella fase 4.

---

## 4. Il cervello del nano

### 4.1 Architettura iniziale
Rete feed-forward completamente connessa: **input → hidden (tanh) → output (lineare, argmax)**.

**Input (~35):**
- 8 celle circostanti (vista 3×3) × one-hot su 4 categorie (`vuoto/attraversabile`, `scavabile`, `oro`, `fungo`) = 32. Il `BEDROCK` è il vettore di soli zeri
- energia residua normalizzata [0, 1] (`energia / START_ENERGY`, troncata a 1)
- direzione dell'oro più vicino entro un raggio `GOLD_SENSE_RADIUS` (R = 8, distanza di Chebyshev): `dx / R`, `dy / R` in [-1, 1], oppure (0, 0) se non c'è oro nel raggio

**Hidden:** 12 neuroni, `tanh`

**Output (5):** `UP`, `DOWN`, `LEFT`, `RIGHT`, `IDLE`; vince l'output con il valore più alto.

Totale parametri ≈ (35×12 + 12) + (12×5 + 5) = **497**.

### 4.2 Rappresentazione
- la rete ha pesi `W1`, `b1`, `W2`, `b2`
- il **genoma** è un `Float64Array` piatto con tutti i parametri (ordine: `W1`, `b1`, `W2`, `b2`, ogni matrice per righe)
- funzioni `encode(net) → genome` e `decode(genome, shape) → net`
- inizializzazione dei pesi: Xavier/Glorot uniforme

### 4.3 Requisiti della libreria `nn`
- operazioni su matrici/vettori minime e leggibili (la chiarezza conta più della velocità)
- `forward(net, input)` che restituisce anche le **attivazioni intermedie**, usate dalla visualizzazione
- `backward(...)` e passo di gradient descent (fase 0; serve per capire le basi e per l'imitation learning in fase 5)
- attivazioni: `tanh`, `sigmoid`, `relu` con le rispettive derivate
- loss: MSE (e cross-entropy più avanti)

---

## 5. Neuroevoluzione

### 5.1 Ciclo di una generazione
1. genera una mappa da `seed(generation)`
2. valuta ogni individuo della popolazione → fitness
3. ordina per fitness e registra le statistiche (max, media, mediana)
4. elitismo: i migliori `ELITE` passano invariati
5. riempi il resto della popolazione: selezione a torneo → crossover → mutazione
6. passa alla generazione successiva

### 5.2 Operatori
- **Selezione a torneo:** si estraggono `TOURNAMENT_K` individui a caso e vince il migliore
- **Crossover:** uniforme gene per gene (in alternativa: a un punto)
- **Mutazione gaussiana:** ogni peso viene mutato con probabilità `MUT_RATE`, aggiungendo `N(0, MUT_SIGMA)`

### 5.3 Fitness

```
fitness = GOLD_WEIGHT * oro
        + EXPLORE_WEIGHT * celle_uniche_visitate
        - IDLE_PENALTY * tick_fermo
```

Rischi di reward hacking da tenere d'occhio:
- **nani immobili** per conservare energia → serve la penalità per l'inattività
- **oscillazione avanti-indietro** → l'esplorazione conta solo le celle *uniche*
- **overfitting della mappa** → mappa nuova a ogni generazione, e fitness **media su `EVAL_MAPS` mappe** (2 all'inizio) per ridurre il rumore del grafico

### 5.4 Parametri iniziali

| Parametro | Valore |
|---|---|
| `POPULATION` | 100 |
| `ELITE` | 5 |
| `TOURNAMENT_K` | 4 |
| `MUT_RATE` | 0.05 (era 0.1) |
| `MUT_SIGMA` | 0.2 (era 0.3) |
| `MAX_TICKS` | 500 |
| `START_ENERGY` | 100 |
| `TICK_COST` | 0.5 |
| `MUSHROOM_ENERGY` | 30 |
| `GOLD_SENSE_RADIUS` | 8 |
| `GOLD_DENSITY` / `MIN_GOLD` | 0.03 / 10 |
| `MUSHROOM_DENSITY` / `MIN_MUSHROOMS` | 0.02 / 6 |
| `EVAL_MAPS` | 4 (era 2) |
| `GOLD_WEIGHT` | 10 |
| `EXPLORE_WEIGHT` | 0.1 |
| `IDLE_PENALTY` | 0.05 |

Tutti i parametri stanno in un unico `config.ts`. Con `TICK_COST` 0.5 un nano che non mangia vive al massimo 200 tick, quindi `MAX_TICKS` conta solo se trova funghi.

**Taratura della fase 2** (300 generazioni, seed 1–3, valutazione del campione su 20 mappe mai viste):

| Mutazione / mappe | Oro per mappa (seed 1 / 2 / 3) | Tick "verso l'oro" |
|---|---|---|
| 0.1 / 0.3 / 2 mappe (valori iniziali) | 2.65 / 2.95 / 3.35 | 35–48% |
| 0.05 / 0.3 / 2 mappe | 3.80 / 3.30 / 2.70 | 48–56% |
| **0.05 / 0.2 / 4 mappe** (adottati) | 4.10 / 3.25 / 4.25 | 51–74% |

Una mutazione più fine conserva meglio i comportamenti già trovati; più mappe riducono la fortuna nella selezione (il costo sale a ~100 ms per generazione in Node).

---

## 6. Visualizzazione

La pagina ha tre modalità:
- **Evoluzione:** il Worker evolve la popolazione; la vista rigioca i 10 migliori dell'ultima generazione sulla prima delle sue mappe. Con "Continua da sola" la generazione successiva parte quando la replica finisce
- **Campione:** un genoma caricato da JSON (di default il *campione alpha* in `genomes/alpha-champion.json`) su una mappa scelta per seed, affiancato al migliore dell'evoluzione in corso
- **Gioca:** il nano si guida da tastiera (frecce/WASD, spazio, R); il pannello del cervello mostra cosa farebbe il campione nella stessa posizione

### 6.1 Vista miniera
- canvas con le tile colorate; ogni nano scava la propria copia della mappa, quindi la vista mostra la griglia del nano selezionato e gli altri come "fantasmi"
- sul nano selezionato: scia delle celle visitate, i vicini letti dai sensori e il raggio dell'oro con una linea verso l'oro sentito
- controlli: play/pausa, velocità (1–250 tick/s), passo singolo, **turbo** (N generazioni senza rendering, nel Worker), stop
- clic su un nano o sulla lista per selezionarlo

### 6.2 Cervello visibile
Il pannello mostra la rete del nano selezionato:
- grafo della rete: nodi organizzati per strato
- **colore del nodo** = attivazione corrente (freddo negativo, caldo positivo)
- **archi** in due modalità: *pesi* (il valore di w) o *contributi* (w · attivazione in ingresso: cosa spinge la decisione in questo tick, la vista più utile per capire il *perché*)
- etichette sugli input (es. `N:oro`, `energia`) e sugli output con il loro valore; l'azione scelta è cerchiata
- passando sopra un nodo si vedono il suo valore e solo i suoi archi
- aggiornamento a ogni tick

### 6.3 Statistiche
- grafico della fitness max e media per generazione
- numero della generazione e seed corrente
- salvataggio/caricamento del genoma migliore (JSON) per riprodurre e confrontare

---

## 7. Struttura del progetto

La cartella del progetto è `evolutionMine/` (il gioco si chiama Deep Delve).

```
evolutionMine/
├── src/
│   ├── config.ts
│   ├── rng.ts                 # RNG con seed (mulberry32, da nodeDwarves)
│   ├── nn/
│   │   ├── math.ts            # operazioni su vettori/matrici
│   │   ├── activations.ts
│   │   ├── network.ts         # create, forward (con attivazioni), encode/decode
│   │   └── train.ts           # backprop, gradient descent, loss
│   ├── world/
│   │   ├── tiles.ts
│   │   ├── grid.ts            # griglia Uint8Array
│   │   ├── noise.ts           # value noise (da nodeDwarves)
│   │   ├── mapgen.ts
│   │   └── world.ts           # stato + applicazione delle azioni
│   ├── agent/
│   │   ├── sensors.ts         # world → vettore di input
│   │   └── dwarf.ts           # input → rete → azione
│   ├── evo/
│   │   ├── population.ts
│   │   ├── operators.ts       # selezione, crossover, mutazione
│   │   └── fitness.ts
│   ├── sim/
│   │   ├── evaluate.ts        # Episode (una partita) + valutazione di un genoma
│   │   ├── replay.ts          # più nani sulla stessa mappa, per la UI
│   │   ├── analysis.ts        # misure di comportamento ("va verso l'oro?")
│   │   ├── genomeFile.ts      # formato JSON dei genomi
│   │   ├── protocol.ts        # messaggi pagina ↔ Worker
│   │   └── worker.ts          # evoluzione e turbo
│   ├── ui/
│   │   ├── canvas.ts
│   │   ├── mineView.ts
│   │   ├── brainView.ts
│   │   ├── charts.ts
│   │   └── style.css
│   └── main.ts
├── scripts/
│   └── train.ts               # evoluzione da riga di comando (npm run train)
├── genomes/
│   └── alpha-champion.json    # campione distribuito con l'alpha
├── tests/
│   ├── rng.test.ts            # riproducibilità, distribuzioni
│   ├── nn.test.ts             # XOR, gradienti numerici vs analitici
│   ├── world.test.ts
│   └── evo.test.ts
├── index.html
├── package.json
└── tsconfig.json
```

**Principio guida:** `nn`, `world`, `agent`, `evo` e `sim` non dipendono dal DOM, quindi girano identici nel browser, nel Worker, nei test e negli script. Gli import usano l'estensione `.ts`, così Node 24 esegue gli script TypeScript direttamente (`node scripts/train.ts`), senza build.

---

## 8. Fasi e criteri di completamento

### Fase 0 — Rete neurale da zero
- [x] scaffold: Vite + TypeScript strict + Vitest (`npm test`, `npm run typecheck`, `npm run dev`)
- [x] `rng.ts` (mulberry32 da nodeDwarves, `gaussian`, `deriveSeed`) con test di riproducibilità
- [x] `math.ts`, `activations.ts`, `network.ts`, `train.ts`
- [x] test: gradient check (gradiente numerico ≈ analitico, errore relativo < 1e-6, anche sulla forma 35→12→5)
- [x] test: la rete impara lo **XOR** (loss < 0.01; con seed 2026 servono 215 epoche) + controprova senza strato nascosto
- [x] demo XOR nel browser (`src/main.ts`)
- **Fatto quando:** i test passano e il codice si spiega da solo — ✅ completata

### Fase 1 — Il mondo
- [x] generazione procedurale con seed (value noise + quantili), tile e regole del tick, con test
- [x] rendering su canvas, nano controllabile da tastiera (modalità **Gioca**)
- **Fatto quando:** si gioca a mano e le regole di energia, scavo e oro funzionano — ✅ completata

### Fase 2 — Evoluzione
- [x] sensori, genoma, popolazione, operatori, fitness, con test
- [x] ciclo delle generazioni + modalità turbo nel Worker; `npm run train` per la riga di comando
- [x] taratura di mutazione e numero di mappe (§5.4)
- **Fatto quando:** la fitness media cresce in modo visibile in 100–200 generazioni e il nano migliore va verso l'oro in modo intenzionale — ✅ completata. Seed 3, 500 generazioni: media da −3.6 a 30.7 in 200 generazioni (45.1 alla 500). Su 20 mappe mai viste il campione raccoglie 5.35 ori per mappa (0.30 il migliore della generazione 0) e, quando sente l'oro, va nella sua direzione nell'82% dei tick (38% alla generazione 0)

### Fase 3 — Cervello visibile
- [x] pannello `brainView` con attivazioni live, archi in modalità pesi/contributi, hover sui nodi
- [x] sensori visibili sulla miniera (vicini letti, raggio e direzione dell'oro)
- [x] grafici di fitness, salvataggio/caricamento del genoma (JSON), campione alpha incluso
- **Fatto quando:** guardando un nano si capisce *perché* si muove in quel modo — ✅ prima versione: con gli archi in modalità *contributi* si vede quali input (es. `oro dx`, `E:scav`) spingono l'azione scelta. Da rivalutare usandola

### Fase 4 — Complicazioni
- [ ] acqua, crolli
- [ ] più nani nella stessa miniera (competizione per l'oro)
- [ ] memoria: input ricorrenti (gli output/hidden del tick precedente)

### Fase 5 — Confronti (facoltativa)
- [ ] NEAT (evoluzione della topologia)
- [ ] imitation learning: registrazione delle partite manuali + training con backprop
- [ ] confronto tra le strategie: chi scava meglio?

---

## 9. Domande aperte

Decise:
- **vista 3×3** per le fasi 1–3; la 5×5 (96 input) diventa un esperimento di confronto in fase 5
- **vista dall'alto**, senza gravità; la miniera "a sezione" è una possibile complicazione in fase 4
- **riuso da nodeDwarves**: progetti separati, si portano solo RNG, value noise e hash (vedi §2)

Ancora aperte:
- sensori a raggi (distanza dalla prima cella di ogni tipo in 8 direzioni) come alternativa al vicinato? Da provare in fase 5
- crossover uniforme o a un punto? Si usa l'uniforme; `onePointCrossover` è già implementato ma non ancora confrontato
- il campione alpha è "avido": scava oro anche nella roccia e spesso muore presto (nessun premio per sopravvivere). È un comportamento coerente con la fitness attuale: va bene così, o la fitness deve premiare anche la sopravvivenza?

---

## 10. Note per Claude Code
1. ~~**Prima di scrivere codice**, analizza il progetto `nodeDwarves`~~ — fatto: risultati in §2 e §9.
2. Procedi **una fase alla volta**, nell'ordine; non passare alla fase successiva finché i criteri di completamento non sono soddisfatti.
3. Per la parte `nn`, privilegia **chiarezza e commenti didattici** rispetto alla performance: lo scopo del progetto è capire.
4. Ogni parte stocastica usa l'RNG con seed passato esplicitamente (niente `Math.random()`).
5. A fine fase, aggiorna le checklist in §8 di questo documento.
