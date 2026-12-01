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
| Rendering | **terminale** (default, `npm start`): ANSI a 24/256 colori e charset CP437 di nodeDwarves; Canvas 2D nel browser (`npm run web`) |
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
| `WATER` (acqua, fase 4) | sì | — (non si scava) | +`WATER_COST` per tick; oltre `DROWN_TICKS` tick consecutivi si annega |
| `UNSTABLE` (roccia instabile, fase 4) | dopo scavo | 2 | diventa `EMPTY` e dopo `COLLAPSE_DELAY` tick **crolla** |

Le due celle della fase 4 compaiono solo nello scenario **profondo** (§3.5).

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

**Regole della fase 4:**
- **acqua:** si attraversa pagando `WATER_COST` in più a ogni tick passato in acqua; dopo più di `DROWN_TICKS` (4) tick consecutivi il nano annega. L'acqua è statica: niente allagamenti (vedi §8, fase 4)
- **crolli:** scavare una roccia instabile costa poco, ma alla fine del tick `scavo + COLLAPSE_DELAY` (3) le celle vuote nel raggio `COLLAPSE_RADIUS` (1) diventano detriti (`DIRT`) e ogni nano nell'area muore. Chi scava ha 3 mosse per allontanarsi di 2 celle
- **più nani nella stessa miniera:** percepiscono tutti il mondo prima che qualcuno agisca; poi le azioni si applicano in un ordine che ruota a ogni tick (nessuno è sempre il primo). Non si bloccano a vicenda; l'oro scavato da uno non c'è più per gli altri
- ogni nano morto ha una causa: `energia`, `annegato` o `crollo`

### 3.4 Generazione della mappa
- bordo di `BEDROCK` largo 1 cella
- interno: value noise frattale (portato da nodeDwarves) decide tra `EMPTY` (gallerie), `DIRT` e `ROCK`, con soglie in `config.ts`
- `GOLD` e `MUSHROOM` sparsi con densità `GOLD_DENSITY` e `MUSHROOM_DENSITY`, con un minimo garantito (`MIN_GOLD`, `MIN_MUSHROOMS`)
- partenza: centro della mappa, sempre in una piccola caverna `EMPTY` 3×3
- stessa mappa (stesso seed) per tutti gli individui di una generazione, così la fitness è confrontabile

Nella fase 2 ogni nano viene valutato **da solo** sulla propria copia della mappa, per una fitness pulita. La competizione nella stessa miniera arriva nella fase 4.

Nello scenario profondo, dopo le gallerie:
- **pozze d'acqua:** un secondo campo di noise; il 6% delle celle interne con il valore più basso diventa acqua (fuori dalla caverna di partenza)
- **roccia instabile:** ogni cella solida accanto all'oro lo diventa con probabilità 0.3 (il rischio sta vicino al premio), più un 3% di celle solide a caso
- questi passi usano seed derivati e non toccano lo stream dell'RNG principale: le mappe dello scenario classico restano identiche a quelle dell'alpha

### 3.5 Scenari
Uno scenario è una configurazione completa con un nome (`SCENARIOS` in `config.ts`). Un genoma salvato ricorda il suo scenario e la sua memoria, perché da questi dipende la forma della rete.

| | Classico (fasi 0–3) | Profondo (fase 4) |
|---|---|---|
| Celle | terra, roccia, oro, funghi | + acqua, roccia instabile |
| Sensori | 35 | 56 (+ acqua/instabile nel one-hot, direzione del fungo, "in acqua", "pericolo", "nani vicini") |
| Memoria | nessuna | azione precedente (5 input) |
| Rete | 35 → 12 → 5 (497 parametri) | 61 → 12 → 5 (809 parametri) |
| Campione incluso | `genomes/alpha-champion.json` | `genomes/deep-champion.json` |

---

## 4. Il cervello del nano

### 4.1 Architettura iniziale
Rete feed-forward completamente connessa: **input → hidden (tanh) → output (lineare, argmax)**.

**Input (~35):**
- 8 celle circostanti (vista 3×3) × one-hot su 4 categorie (`vuoto/attraversabile`, `scavabile`, `oro`, `fungo`) = 32. Il `BEDROCK` è il vettore di soli zeri
- energia residua normalizzata [0, 1] (`energia / START_ENERGY`, troncata a 1)
- direzione dell'oro più vicino entro un raggio `GOLD_SENSE_RADIUS` (R = 8, distanza di Chebyshev): `dx / R`, `dy / R` in [-1, 1], oppure (0, 0) se non c'è oro nel raggio

Nello scenario **profondo** (fase 4) gli input diventano 56 più la memoria:
- one-hot su 6 categorie (+ `acqua`, `instab`) = 48
- energia, `oro dx`, `oro dy`
- `fungo dx`, `fungo dy`: direzione del fungo più vicino entro R (aggiunto dopo gli esperimenti: senza, i nani trovavano i funghi solo per caso)
- `in acqua` = tick consecutivi in acqua / `DROWN_TICKS`
- `pericolo` = 1 se il nano è nell'area di un crollo in arrivo
- `nani vicini` = altri nani vivi entro 3 celle, / 3, troncato a 1
- **memoria:** l'azione del tick precedente in one-hot (`prima:UP`…). L'alternativa `hidden` (rete di Elman: le 12 attivazioni nascoste del tick precedente) è disponibile ma ha reso meno (§8)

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
- loss: MSE e, per la classificazione dell'imitation learning (fase 5), cross-entropy su softmax (`∂L/∂o = softmax(o) − target`)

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
        + SURVIVAL_WEIGHT * tick_vissuti      (fase 4, default 0)
```

Rischi di reward hacking da tenere d'occhio:
- **nani immobili** per conservare energia → serve la penalità per l'inattività
- **oscillazione avanti-indietro** → l'esplorazione conta solo le celle *uniche*
- **overfitting della mappa** → mappa nuova a ogni generazione, e fitness **media su `EVAL_MAPS` mappe** (2 all'inizio) per ridurre il rumore del grafico

**Premiare la sopravvivenza?** I campioni sono "avidi": scavano oro anche nella roccia e muoiono presto (vita media 60–70 tick su 500). Prova con `SURVIVAL_WEIGHT` (300 generazioni, seed 1–3, campione su 20 mappe nuove):

| Scenario | `SURVIVAL_WEIGHT` | Oro per mappa | Vita media | Funghi mangiati |
|---|---|---|---|---|
| classico | 0 | 3.87 | 67 | ~0.3 |
| classico | 0.02 | 3.18 | 76 | — |
| classico | 0.05 | 3.67 | 101 | — |
| profondo | 0 | 2.40 | 62 | 0.3 |
| profondo | 0.05 | 2.07 | 240 | 3.6 |

- **pro:** con il premio i nani vivono 3–4 volte di più, mangiano funghi e sembrano più "nani"
- **contro:** raccolgono meno oro, che è l'obiettivo; il comportamento lungo è anche più lento da guardare

**Decisione:** `SURVIVAL_WEIGHT = 0`. Resta configurabile (`npm run train -- --survival 0.05`) per chi vuole nani prudenti.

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

Deep Delve si gioca di default **nel terminale** (`src/tui/`), come nodeDwarves: stessa code page 437 (`☻ · ░ ▓ █ ♦ φ ≈ ▒`), stesse cornici `╔═╦…╦═╗ / ║░║`, colori ANSI a 24 bit con ripiego sulla palette a 256. Le tre modalità e i tasti sono gli stessi del browser; l'evoluzione gira in un `worker_thread` con lo stesso codice del Web Worker (`sim/evolutionHost.ts`). Il pannello del cervello nel terminale non disegna il grafo: mostra le uscite, lo strato nascosto a colori e il **perché** della scelta, cioè gli input con il contributo più alto (gradiente × input, `agent/explain.ts`). Il layout si adatta alla finestra: cornice da 132×34, celle larghe 2 caratteri da 120 colonne, 1 carattere per cella sotto.

Il browser (`npm run web`) resta la vista più ricca, con il grafo completo della rete e il grafico della fitness.

Un selettore in alto sceglie lo **scenario** (classico o profondo, §3.5): evoluzione, campione e gioco usano le sue regole. La pagina ha tre modalità:
- **Evoluzione:** il Worker evolve la popolazione; la vista rigioca i 10 migliori dell'ultima generazione sulla prima delle sue mappe. Con "Continua da sola" la generazione successiva parte quando la replica finisce
- **Campione:** un genoma caricato da JSON (di default il campione dello scenario) su una mappa scelta per seed, affiancato ai 3 migliori dell'evoluzione in corso. Con **Stessa miniera** giocano tutti insieme (arena, cappucci colorati) e si contendono l'oro
- **Gioca:** il nano si guida da tastiera (frecce/WASD, spazio, R); il pannello del cervello mostra cosa farebbe il campione nella stessa posizione. Con **Registra** le tue mosse diventano esempi; **Addestra allievo** allena con la backpropagation una rete che le imita (fase 5) e la mette in arena. Le partite si salvano e ricaricano in JSON

In **Evoluzione** si sceglie anche l'algoritmo: rete a strati fissi o **NEAT** (il pannello del cervello disegna allora il grafo con i neuroni nascosti nati dalle mutazioni). In **Campione** un menu elenca tutti i genomi inclusi in `genomes/` per lo scenario attivo.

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
│   │   ├── brain.ts           # interfaccia Brain, rete a strati con memoria
│   │   └── explain.ts         # perché ha scelto: gradiente × input
│   ├── learn/
│   │   └── imitation.ts       # imitation learning: cloning, DAgger, addestramento a mini-batch
│   ├── neat/
│   │   ├── genome.ts          # geni, innovazioni, mutazioni, crossover, compatibilità
│   │   ├── network.ts         # ordinamento topologico, attivazione, NeatBrain
│   │   ├── population.ts      # specie, fitness condivisa, stagnazione
│   │   └── file.ts            # formato JSON dei genomi NEAT
│   ├── evo/
│   │   ├── population.ts
│   │   ├── operators.ts       # selezione, crossover, mutazione
│   │   └── fitness.ts
│   ├── sim/
│   │   ├── evaluate.ts        # Match (una partita, uno o più nani) + valutazione
│   │   ├── brainFile.ts       # da un file JSON a un cervello pronto a giocare
│   │   ├── replay.ts          # più nani sulla stessa mappa, per la UI
│   │   ├── analysis.ts        # misure di comportamento ("va verso l'oro?")
│   │   ├── genomeFile.ts      # formato JSON dei genomi
│   │   ├── protocol.ts        # messaggi pagina ↔ Worker
│   │   ├── evolutionHost.ts   # evoluzione in background, condivisa da browser e terminale
│   │   └── worker.ts          # evoluzione e turbo
│   ├── tui/                   # interfaccia da terminale (default)
│   │   ├── main.ts            # avvio e opzioni (npm start)
│   │   ├── app.ts             # modalità, tasti, pannelli
│   │   ├── mine.ts            # la miniera nel charset di nodeDwarves
│   │   ├── screen.ts          # griglia di celle → ANSI, cornici
│   │   └── evolveWorker.ts    # evoluzione in un worker_thread
│   ├── ui/
│   │   ├── canvas.ts
│   │   ├── mineView.ts
│   │   ├── brainView.ts
│   │   ├── charts.ts
│   │   └── style.css
│   └── main.ts
├── scripts/
│   ├── train.ts               # evoluzione da riga di comando (npm run train)
│   ├── compare.ts             # confronto tra genomi salvati (npm run compare)
│   └── imitate.ts             # imitation learning da campione o da partite (npm run imitate)
├── genomes/
│   ├── alpha-champion.json    # campione dello scenario classico
│   └── deep-champion.json     # campione dello scenario profondo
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
- [x] acqua (si annega), roccia instabile che crolla, con test delle regole
- [x] più nani nella stessa miniera: percezione simultanea, ordine a rotazione, valutazione a gruppi (`COMPETITORS`), arena nella UI
- [x] memoria: azione precedente o strato nascosto precedente (rete di Elman), configurabile
- [x] scenari (classico/profondo) e campione del profondo
- ✅ completata. Le scelte, con gli esperimenti che le motivano (300 generazioni, seed 1–3, campione su 20 mappe nuove, salvo dove indicato):

**Acqua statica o che allaga?** Statica. *Pro:* regola semplice, leggibile dai sensori, valutazione veloce. *Contro:* niente allagamenti emergenti. Un'acqua che si espande quando si scava accanto renderebbe la mappa dipendente dalla storia, più difficile da imparare con una vista 3×3.

**Crolli: come si interpreta "scavato sotto" in una vista dall'alto?** Il crollo parte dalla roccia instabile scavata, con un ritardo che lascia il tempo di scappare. *Pro:* un rischio evitabile e un input chiaro (`pericolo`). *Contro:* il nano deve imparare a scappare, cosa che accade poco: nel profondo il 20–40% delle partite finisce in un crollo.

**Memoria:**

| Memoria | Oro per mappa (senza sensore funghi) | Oro per mappa (con sensore funghi) |
|---|---|---|
| nessuna | 1.75 | 2.08 |
| azione precedente | 2.13 | **2.40** |
| strato nascosto precedente (Elman) | 1.60 | 1.88 |

L'azione precedente costa solo 5 input e aiuta a non oscillare; lo stato nascosto aggiunge 12 input e 144 pesi, e in 300 generazioni non ripaga (più parametri da ottimizzare, più crolli: 40–65%). **Decisione:** memoria `action` nel profondo.

**Sensore dei funghi:** aggiunto perché senza i nani mangiavano in media 0.1–0.3 funghi (li vedevano solo se adiacenti). Migliora tutte le varianti di memoria (+0.3 ori). I funghi mangiati restano pochi: il ritorno arriva solo dopo, e la selezione premia di più l'oro subito.

**Competizione in addestramento?** Valutare i nani a gruppi di 4 nella stessa miniera, 600 generazioni:

| Addestramento | Oro da solo | Oro tutti insieme (4 nani, 60 mappe) |
|---|---|---|
| da solo | 3.02 | 2.11–2.47, più vittorie |
| a gruppi di 4 | 2.63 | 1.62–1.95 |

Con 30–40 pepite per mappa e 4 nani la contesa è rara: conta l'efficienza personale, e i gruppi casuali aggiungono solo rumore alla fitness. **Decisione:** `COMPETITORS = 1` per l'addestramento; la competizione resta configurabile (`--competitors 4`) e visibile nell'arena della UI.

**Più generazioni contano più di tutto:** nel profondo, da 300 a 600 generazioni l'oro passa da 2.40 a 3.02. Il campione del profondo (`genomes/deep-champion.json`, seed 3, 1000 generazioni) raccoglie 3.08 ori per mappa su 60 mappe di prova, contro 5.35 del campione alpha nel classico.

### Fase 5 — Confronti (facoltativa)
- [x] NEAT (evoluzione della topologia): innovazioni, crossover allineato, speciazione con soglia adattiva, fitness condivisa, stagnazione; grafo nel pannello del cervello; `--algo neat` e selettore nella UI
- [x] imitation learning: cross-entropy su softmax, behavior cloning e DAgger (`npm run imitate`), registrazione delle partite manuali e addestramento dell'allievo nella UI
- [x] confronto tra le strategie (`npm run compare`, anche nella stessa miniera con `--versus`)
- [x] domande aperte di §9: vista 5×5 e a raggi, crossover a un punto
- ✅ completata

**Il confronto.** 100 mappe di prova mai viste (seed 9000), prima ogni nano da solo, poi tutti insieme nella stessa miniera. Tutti i genomi sono in `genomes/` e si possono scegliere nella modalità Campione.

*Scenario classico:*

| Strategia | Come nasce | Costo | Oro da solo | Vita | Funghi | Oro insieme | Vittorie |
|---|---|---|---|---|---|---|---|
| rete casuale | pesi Xavier | — | 0.03 | 198 | 0.1 | 0.00 | 0 |
| campione alpha | rete a strati 35→12→5, vista 3×3, 500 generazioni | ~1 min | 4.52 | 83 | 0.7 | 3.19 | 15 |
| allievo dell'alpha | backprop: cloning + 2 giri di DAgger | ~5 s (più l'insegnante) | 4.48 | 78 | 0.6 | 3.55 | 20 |
| NEAT | 500 generazioni, topologia libera (17 neuroni nascosti, 267 connessioni) | ~4 min | 2.83 | 106 | 0.5 | 2.59 | 10 |
| **rete a raggi** | rete a strati, vista a raggi, 500 generazioni | ~2 min | **6.06** | **204** | **3.4** | **5.10** | **55** |

*Scenario profondo:*

| Strategia | Come nasce | Oro da solo | Morti in crolli | Oro insieme | Vittorie |
|---|---|---|---|---|---|
| rete casuale | — | 0.01 | 3% | 0.05 | 2 |
| campione profondo | rete a strati 61→12→5, 1000 generazioni | 3.21 | 22% | 2.30 | 42 |
| allievo del profondo | cloning + 2 giri di DAgger | 3.06 | 26% | 2.40 | 45 |
| NEAT | 600 generazioni | 1.07 | 38% | 0.87 | 11 |

**Chi scava meglio, e perché:**
- **Cosa vede conta più di come impara.** A parità di rete e di algoritmo, la vista a raggi batte la 3×3 del 34% da sola e vince più della metà delle partite in miniera condivisa. Vedendo funghi e gallerie a distanza, il nano a raggi ha imparato a nutrirsi (3.4 funghi a partita) e vive più del doppio: è l'unico che a volte arriva vivo alla fine
- **L'imitazione è il modo più economico di copiare una strategia, non di trovarne una nuova.** L'allievo raggiunge l'insegnante in pochi secondi di backprop invece di minuti di evoluzione, ma non lo supera: copia anche le sue abitudini. Il campione alpha non va mai a destra (0% delle mosse registrate), quindi l'allievo non ha nessun esempio di RIGHT da cui imparare. Il solo cloning perde un po' (4.06 contro 4.42 ori sulle mappe di prova di `npm run imitate`); DAgger recupera la differenza perché insegna anche cosa fare negli errori dell'allievo. In miniera condivisa l'allievo prende un po' più oro dell'insegnante: giocano quasi uguali, si contendono le stesse pepite e piccole differenze decidono chi arriva prima
- **NEAT qui rende meno.** Parte già da 180–310 connessioni (ogni input a ogni azione): lo spazio da esplorare è grande, ogni generazione costa di più (grafo invece di moltiplicazioni tra matrici) e la speciazione divide 100 individui in gruppi piccoli. Con 8 specie l'oro scendeva a 2.18; con 2–3 specie la media era più alta (3.27) ma molto variabile tra i seed (1.50–5.15); con 4 specie (scelta finale) è più stabile (2.45–2.95). Nel profondo, con 61 input, la differenza con la rete a strati è netta. Il punto di forza di NEAT, reti piccole che crescono solo dove serve, si vedrebbe meglio partendo da reti sparse e con popolazioni più grandi (§9)
- **Ottimizzazione:** l'attivazione delle reti NEAT con array invece di mappe è circa 3 volte più veloce (1.1 µs contro 3.2 µs per decisione)

**Un bug trovato dal confronto:** nella stessa miniera tutti i nani ricevevano i sensori della configurazione della partita, quindi il nano a raggi riceveva input 3×3 (stessa lunghezza, nessun errore, significato sbagliato) e sembrava il peggiore (1.51 ori). Ora ogni nano di un `Match` ha la propria configurazione dei sensori; c'è un test.

---

## 9. Domande aperte

Decise:
- **vista dall'alto**, senza gravità: la miniera "a sezione" non è stata necessaria per avere complicazioni interessanti (acqua e crolli funzionano anche dall'alto)
- **riuso da nodeDwarves**: progetti separati, si portano solo RNG, value noise e hash (vedi §2)
- **vista 3×3, 5×5 o a raggi?** Provate in fase 5 (`SensorConfig.VIEW`, `npm run train -- --view …`), 300 generazioni, seed 1–3, campione su 20 mappe nuove:

  | Vista | Input | Oro per mappa, classico | Oro per mappa, profondo |
  |---|---|---|---|
  | 3×3 (one-hot delle 8 vicine) | 35 / 61 | 3.87 | **2.40** |
  | 5×5 (one-hot delle 24 celle) | 99 | 2.90 | — |
  | raggi (8 direzioni: spazio libero e distanza della prima cella di ogni categoria) | 35 / 61 | **5.28** | 2.47 |

  - **5×5:** più informazione ma tre volte gli input (1260 pesi solo nel primo strato): in 300 generazioni l'evoluzione non riesce a sfruttarla
  - **raggi:** stessi input della 3×3 ma "vedono lontano" (8 celle) e in forma già riassunta: nel classico +36% di oro. Nel profondo il vantaggio sparisce, con più morti nei crolli: lì conta sapere *esattamente* cosa c'è nella cella accanto (roccia instabile, acqua), che il raggio mescola con il resto della direzione
  - **decisione:** lo scenario classico resta 3×3 (è la base delle fasi 0–3 e del campione alpha); la vista a raggi è un'opzione, e il suo campione è incluso per il confronto (§8, fase 5). Il profondo resta 3×3
- **crossover uniforme o a un punto?** Nel classico il crossover a un punto dà un po' più oro (4.17 contro 3.87), nel profondo molto meno (1.77 contro 2.40). Il crossover a un punto conserva blocchi di geni vicini, cioè i pesi in ingresso di uno stesso neurone: nella rete piccola aiuta, in quella da 809 pesi rompe più spesso combinazioni utili. **Decisione:** uniforme (`EvolutionConfig.CROSSOVER`)

Ancora aperte:
- i nani raramente imparano a scappare dai crolli: servirebbe un sensore con la *direzione* della via di fuga, o più generazioni?
- NEAT con popolazioni più grandi (150–300) e reti iniziali sparse: la letteratura le usa, qui non sono state provate per tenere confrontabili i tempi
- imitazione da partite umane: il flusso è pronto nella UI, ma servono partite giocate davvero (centinaia di mosse) per dire quanto bene un allievo impara da una persona

---

## 10. Note per Claude Code
1. ~~**Prima di scrivere codice**, analizza il progetto `nodeDwarves`~~ — fatto: risultati in §2 e §9.
2. Procedi **una fase alla volta**, nell'ordine; non passare alla fase successiva finché i criteri di completamento non sono soddisfatti.
3. Per la parte `nn`, privilegia **chiarezza e commenti didattici** rispetto alla performance: lo scopo del progetto è capire.
4. Ogni parte stocastica usa l'RNG con seed passato esplicitamente (niente `Math.random()`).
5. A fine fase, aggiorna le checklist in §8 di questo documento.
