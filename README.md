# Deep Delve ⛏️

Una miniera 2D popolata da nani guidati da piccole reti neurali **scritte da zero** (niente librerie di ML), che evolvono generazione dopo generazione. Il "cervello" di ogni nano è visibile mentre gioca.

Versione **0.4.0-alpha.1**: tutte le fasi (0–5) del [documento di progetto](DESIGN.md), giocabili nel terminale.

## Avvio

Serve Node 24 o successivo. Deep Delve gira **nel terminale** (come nodeDwarves, con lo stesso charset); il browser resta disponibile.

```bash
npm install
npm start        # gioca nel terminale
```

Varianti utili:

```bash
npm start -- --scenario deep                          # scenario profondo
npm start -- --mode champion                          # parte dalla modalità Campione
npm start -- --mode manual                            # parte dalla modalità Gioca
npm start -- --genome genomes/classic-rays.json       # guarda un genoma salvato
npm start -- --algo neat                              # evoluzione con NEAT
npm start -- --help                                   # tutte le opzioni
```

Servono almeno **120×30** caratteri (con **132×34** compare anche la cornice in stile nodeDwarves); in finestre più strette (fino a 78 colonne) la mappa usa un carattere per cella. I colori a 24 bit vengono riconosciuti da soli; con Terminal.app di macOS si usa la palette a 256 colori (`--colors truecolor|256` per forzarla).

**Tasti** (premi `?` per vederli in gioco):

| Tasto | Azione |
|---|---|
| `1` `2` `3` | Evoluzione, Campione, Gioca |
| `p` | scenario classico / profondo |
| `+` `-` | velocità |
| `spazio` `.` | pausa, un tick alla volta |
| `↑` `↓` `tab` | scegli il nano da osservare |
| `g` `t` `x` | +1 generazione, turbo (50 generazioni), stop |
| `a` `r` | algoritmo (rete a strati / NEAT), nuova run |
| `c` `i` `m` | altro genoma, tutti nella stessa miniera, nuova mappa |
| `w` | salva il genoma del nano selezionato in `genomes/salvati/` |
| frecce / `WASD`, `spazio` | in Gioca: muovi e scava, resta fermo |
| `o` `l` | in Gioca: registra le tue mosse, addestra l'allievo |
| `q` | esci |

**La mappa** usa i caratteri di nodeDwarves (code page 437): `☻` nano, `·` galleria, `░` terra, `▓` roccia, `█` bedrock, `♦` oro, `φ` fungo, `≈` acqua, `▒` roccia instabile, `x` nano morto. I crolli in arrivo sono le celle rosse con il conto alla rovescia; la scia azzurra è il percorso del nano selezionato, la linea dorata va verso l'oro che sente.

**Il pannello di destra** mostra il nano selezionato, le 5 uscite della rete (la scelta è `►`), lo strato nascosto a colori e il **perché** della scelta: gli input che hanno spinto di più verso quell'azione (gradiente × input), poi i nani e il grafico della fitness.

### Nel browser

```bash
npm run web      # http://localhost:5173, con il grafo completo della rete
npm run build    # build statica in dist/
```

### Altri comandi

```bash
npm test
npm run train -- --scenario deep --generations 600 --seed 1 --out genomes/mio.json
npm run compare -- --random classic --versus genomes/alpha-champion.json genomes/classic-rays.json
npm run imitate -- --teacher genomes/alpha-champion.json --dagger 2 --out genomes/allievo.json
```

`npm run train` evolve senza rendering e alla fine confronta, su mappe mai viste, il migliore della prima generazione con il campione dell'ultima (oro, vita, funghi, cause di morte). Accetta `--algo mlp|neat`, `--scenario`, `--view grid3|grid5|rays`, `--memory none|action|hidden`, `--competitors`, `--crossover uniform|onePoint`, `--survival`, `--population`, `--eval-maps`, `--mut-rate`, `--mut-sigma` ed `--elite`.

`npm run imitate` addestra con la backpropagation una rete che imita un campione (behavior cloning, poi DAgger) o partite registrate a mano (`--demos partite.json`).

`npm run compare` fa giocare più genomi salvati sulle stesse mappe; `--random classic|deep` aggiunge una rete casuale come riferimento, `--versus` li mette anche tutti nella stessa miniera.

## Scenari

- **Classico** (fasi 0–3): terra, roccia, oro e funghi; ogni nano da solo; rete 35 → 12 → 5.
- **Profondo** (fase 4): pozze d'acqua (si annega), roccia instabile che crolla (spesso accanto all'oro), sensore dei funghi, conteggio degli altri nani e memoria dell'ultima mossa; rete 61 → 12 → 5.

## Cosa si può fare (terminale e browser)

- **Evoluzione:** la popolazione (100 nani, rete a strati o **NEAT**) evolve in un Web Worker; la miniera rigioca i 10 migliori dell'ultima generazione. **Turbo** fa N generazioni senza rendering. Il grafico mostra fitness massima, media e mediana.
- **Campione:** scegli uno dei genomi inclusi o caricane uno salvato (JSON) e guardalo su una mappa a scelta, accanto ai migliori dell'evoluzione in corso. Con **Stessa miniera** giocano tutti insieme e si contendono l'oro.
- **Gioca:** guida tu il nano (frecce/WASD per muovere e scavare, spazio per restare fermo, R per ricominciare); il pannello del cervello mostra cosa farebbe il campione al tuo posto. Con **Registra** le tue mosse diventano esempi e **Addestra allievo** allena una rete che gioca come te.

Cliccando un nano si vede la sua rete: colore dei nodi = attivazione, archi = pesi oppure **contributi** (peso × input, cioè cosa sta spingendo la decisione in quel momento). Sulla miniera sono evidenziati i vicini che il nano legge, la direzione dell'oro che sente e i crolli in arrivo con il conto alla rovescia.

## I genomi inclusi

Oro raccolto per mappa su 100 mappe nuove, da solo e tutti insieme nella stessa miniera (dettagli in DESIGN.md, fase 5):

| File | Scenario | Come è nato | Da solo | Insieme |
|---|---|---|---|---|
| `alpha-champion.json` | classico | rete a strati, 500 generazioni | 4.52 | 3.19 |
| `classic-student.json` | classico | imitation learning dall'alpha (cloning + DAgger) | 4.48 | 3.55 |
| `classic-neat.json` | classico | NEAT, 500 generazioni | 2.83 | 2.59 |
| `classic-rays.json` | classico | rete a strati con vista a raggi, 500 generazioni | **6.06** | **5.10** |
| `deep-champion.json` | profondo | rete a strati, 1000 generazioni | **3.21** | 2.30 |
| `deep-student.json` | profondo | imitation learning dal campione profondo | 3.06 | **2.40** |
| `deep-neat.json` | profondo | NEAT, 600 generazioni | 1.07 | 0.87 |

## Struttura

Il codice di simulazione (`src/nn`, `src/world`, `src/agent`, `src/evo`, `src/sim`) non dipende dal DOM e gira identico nel browser, nel Worker, nei test e negli script Node. Dettagli, regole, esperimenti e scelte sono in [DESIGN.md](DESIGN.md).
