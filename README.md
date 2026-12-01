# Deep Delve ⛏️

Una miniera 2D popolata da nani guidati da piccole reti neurali **scritte da zero** (niente librerie di ML), che evolvono generazione dopo generazione. Il "cervello" di ogni nano è visibile mentre gioca.

Versione **0.2.0-alpha.1**: fasi 0–4 del [documento di progetto](DESIGN.md).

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
npm run compare -- genomes/alpha-champion.json genomes/deep-champion.json
```

`npm run train` evolve senza rendering e alla fine confronta, su mappe mai viste, il migliore della prima generazione con il campione dell'ultima (oro, vita, funghi, cause di morte). Accetta `--scenario`, `--memory none|action|hidden`, `--competitors`, `--survival`, `--population`, `--eval-maps`, `--mut-rate`, `--mut-sigma` ed `--elite`.

`npm run compare` fa giocare più genomi salvati sulle stesse mappe; con `--versus` li mette anche tutti nella stessa miniera.

## Scenari

- **Classico** (fasi 0–3): terra, roccia, oro e funghi; ogni nano da solo; rete 35 → 12 → 5.
- **Profondo** (fase 4): pozze d'acqua (si annega), roccia instabile che crolla (spesso accanto all'oro), sensore dei funghi, conteggio degli altri nani e memoria dell'ultima mossa; rete 61 → 12 → 5.

## Cosa si può fare

- **Evoluzione:** la popolazione (100 nani) evolve in un Web Worker; la miniera rigioca i 10 migliori dell'ultima generazione. **Turbo** fa N generazioni senza rendering. Il grafico mostra fitness massima, media e mediana.
- **Campione:** carica un genoma salvato (JSON) o il campione dello scenario e guardalo su una mappa a scelta, accanto ai migliori dell'evoluzione in corso. Con **Stessa miniera** giocano tutti insieme e si contendono l'oro.
- **Gioca:** guida tu il nano (frecce/WASD per muovere e scavare, spazio per restare fermo, R per ricominciare); il pannello del cervello mostra cosa farebbe il campione al tuo posto.

Cliccando un nano si vede la sua rete: colore dei nodi = attivazione, archi = pesi oppure **contributi** (peso × input, cioè cosa sta spingendo la decisione in quel momento). Sulla miniera sono evidenziati i vicini che il nano legge, la direzione dell'oro che sente e i crolli in arrivo con il conto alla rovescia.

## I campioni

| File | Scenario | Come è nato | Oro per mappa (mappe nuove) |
|---|---|---|---|
| `genomes/alpha-champion.json` | classico | 500 generazioni, seed 3 | 5.35 |
| `genomes/deep-champion.json` | profondo | 1000 generazioni, seed 3 | 3.08 |

## Struttura

Il codice di simulazione (`src/nn`, `src/world`, `src/agent`, `src/evo`, `src/sim`) non dipende dal DOM e gira identico nel browser, nel Worker, nei test e negli script Node. Dettagli, regole, esperimenti e scelte sono in [DESIGN.md](DESIGN.md).
