# Deep Delve ⛏️

Una miniera 2D popolata da nani guidati da piccole reti neurali **scritte da zero** (niente librerie di ML), che evolvono generazione dopo generazione. Il "cervello" di ogni nano è visibile mentre gioca.

Versione **0.1.0-alpha.1**: fasi 0–3 del [documento di progetto](DESIGN.md).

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
npm run train -- --generations 300 --seed 1 --out genomes/mio.json
```

`npm run train` evolve senza rendering e alla fine confronta, su 20 mappe mai viste, il migliore della prima generazione con il campione dell'ultima. Accetta anche `--population`, `--eval-maps`, `--mut-rate`, `--mut-sigma` ed `--elite` per gli esperimenti.

## Cosa si può fare

- **Evoluzione:** la popolazione (100 nani) evolve in un Web Worker; la miniera rigioca i 10 migliori dell'ultima generazione. **Turbo** fa N generazioni senza rendering. Il grafico mostra fitness massima, media e mediana.
- **Campione:** carica un genoma salvato (JSON) o il *campione alpha* e guardalo su una mappa a scelta, accanto al migliore dell'evoluzione in corso.
- **Gioca:** guida tu il nano (frecce/WASD per muovere e scavare, spazio per restare fermo, R per ricominciare); il pannello del cervello mostra cosa farebbe il campione al tuo posto.

Cliccando un nano si vede la sua rete: colore dei nodi = attivazione, archi = pesi oppure **contributi** (peso × input, cioè cosa sta spingendo la decisione in quel momento). Sulla miniera sono evidenziati i vicini che il nano legge e la direzione dell'oro che sente.

## Il campione alpha

`genomes/alpha-champion.json` è stato evoluto con `npm run train -- --generations 500 --seed 3`. Su 20 mappe mai viste raccoglie in media 5.35 ori per mappa (contro 0.30 del migliore della generazione 0) e, quando sente dell'oro, si muove verso di esso nell'82% dei tick.

## Struttura

Il codice di simulazione (`src/nn`, `src/world`, `src/agent`, `src/evo`, `src/sim`) non dipende dal DOM e gira identico nel browser, nel Worker, nei test e negli script Node. Dettagli, regole e scelte sono in [DESIGN.md](DESIGN.md).
