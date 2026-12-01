# Deep Delve ⛏️

Una miniera 2D popolata da nani guidati da piccole reti neurali **scritte da zero** (niente librerie di ML), che evolvono generazione dopo generazione. Il "cervello" di ogni nano è visibile mentre gioca.

Versione **0.3.0-alpha.1**: tutte le fasi (0–5) del [documento di progetto](DESIGN.md).

## Avvio

Serve Node 24 o successivo.

```bash
npm install
npm run dev      # apre l'app su http://localhost:5173
```

Altri comandi:

```bash
npm test         # test (rete neurale, mondo, evoluzione)
npm run build    # typecheck + build statica in dist/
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

## Cosa si può fare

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
