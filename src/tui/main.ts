/**
 * Avvio di Deep Delve nel terminale (il modo predefinito per giocare).
 *
 *   npm start
 *   npm start -- --scenario deep --mode champion
 *   npm start -- --genome genomes/classic-rays.json
 *   npm start -- --snapshot --mode champion --ticks 60    (una schermata, senza tastiera)
 */

import { parseArgs } from 'node:util';
import { SCENARIOS, type ScenarioId } from '../config.ts';
import { TerminalApp, type Mode } from './app.ts';
import { detectColorMode, type ColorMode } from './screen.ts';

const { values } = parseArgs({
  options: {
    scenario: { type: 'string', default: 'classic' },
    mode: { type: 'string', default: 'evolve' },
    algo: { type: 'string', default: 'mlp' },
    seed: { type: 'string', default: '1' },
    map: { type: 'string', default: '1' },
    genome: { type: 'string' },
    colors: { type: 'string' },
    snapshot: { type: 'boolean', default: false },
    ticks: { type: 'string', default: '40' },
    width: { type: 'string', default: '132' },
    height: { type: 'string', default: '34' },
    help: { type: 'boolean', default: false },
  },
});

if (values.help) {
  console.log(`Deep Delve nel terminale

  npm start [-- opzioni]

  --scenario classic|deep     scenario iniziale (default classic)
  --mode evolve|champion|manual   modalità iniziale (default evolve)
  --algo mlp|neat             algoritmo dell'evoluzione (default mlp)
  --seed N                    seed della run di evoluzione (default 1)
  --map N                     seed della mappa per Campione e Gioca (default 1)
  --genome file.json          genoma da guardare in modalità Campione
  --colors truecolor|256      forza i colori (di default si riconosce il terminale)
  --snapshot [--ticks N]      stampa una sola schermata dopo N tick e esce

  In gioco: ? per l'aiuto, q per uscire.`);
  process.exit(0);
}

const scenario = values.scenario as ScenarioId;
const mode = values.mode as Mode;
if (!(scenario in SCENARIOS)) throw new Error(`Scenario sconosciuto: ${scenario}`);
if (!['evolve', 'champion', 'manual'].includes(mode)) throw new Error(`Modalità sconosciuta: ${mode}`);

const colorMode: ColorMode = values.colors === 'truecolor' || values.colors === '256' ? values.colors : detectColorMode();

const app = new TerminalApp({
  scenario,
  mode,
  algorithm: values.algo === 'neat' ? 'neat' : 'mlp',
  runSeed: Number(values.seed),
  mapSeed: Number(values.map),
  colorMode,
  ...(values.genome ? { genome: values.genome } : {}),
});

if (values.snapshot) {
  process.stdout.write(`${app.snapshot(Number(values.ticks), Number(values.width), Number(values.height))}\n`);
  process.exit(0);
}

if (!process.stdin.isTTY || !process.stdout.isTTY) {
  console.error('Deep Delve va avviato in un terminale interattivo (oppure usa --snapshot).');
  process.exit(1);
}

app.start();
