/**
 * Starts Deep Delve in the terminal (the default way to play).
 *
 *   npm start                          the infinite mine (the clan resumes from saves/clan.json)
 *   npm start -- --new --seed 7        a new clan (its council keeps the experience)
 *   npm start -- --new --forget        everything from scratch, council included
 *   npm start -- --lab                 the lab: Classic and Deep scenarios, evolution, champions
 *   npm start -- --lab --scenario deep --mode champion
 *   npm start -- --snapshot            a single screen, no keyboard
 */

import { parseArgs } from 'node:util';
import { SCENARIOS, type ScenarioId } from '../config.ts';
import { DEFAULT_SAVE, loadClan } from '../delve/save.ts';
import { TerminalApp, type Mode } from './app.ts';
import { DelveApp } from './delveApp.ts';
import { detectColorMode, type ColorMode } from './screen.ts';

const { values } = parseArgs({
  options: {
    lab: { type: 'boolean', default: false },
    save: { type: 'string', default: DEFAULT_SAVE },
    new: { type: 'boolean', default: false },
    forget: { type: 'boolean', default: false },
    scenario: { type: 'string', default: 'classic' },
    mode: { type: 'string', default: 'evolve' },
    algo: { type: 'string', default: 'mlp' },
    seed: { type: 'string', default: '1' },
    map: { type: 'string', default: '1' },
    genome: { type: 'string' },
    colors: { type: 'string' },
    snapshot: { type: 'boolean', default: false },
    ticks: { type: 'string', default: '40' },
    generations: { type: 'string', default: '10' },
    width: { type: 'string', default: '132' },
    height: { type: 'string', default: '34' },
    help: { type: 'boolean', default: false },
  },
});

if (values.help) {
  console.log(`Deep Delve in the terminal

  npm start [-- options]

  The infinite mine (default)
  --save file.json            where the clan is saved (default ${DEFAULT_SAVE})
  --new [--seed N]            a new clan (overwrites the save)
  --forget                    the council forgets its experience (kept as knowledge.json.bak)
                              --new --forget starts everything from scratch

  The lab (--lab)
  --scenario classic|deep     starting scenario (default classic)
  --mode evolve|champion|manual   starting mode (default evolve)
  --algo mlp|neat             evolution algorithm (default mlp)
  --seed N                    seed of the evolution run (default 1)
  --map N                     map seed for Champion and Play (default 1)
  --genome file.json          genome to watch in Champion mode

  For both
  --colors truecolor|256      force the colors (by default the terminal is detected)
  --snapshot [--ticks N] [--generations N]   print a single screen and exit

  In game: ? for help, q to quit.`);
  process.exit(0);
}

const colorMode: ColorMode = values.colors === 'truecolor' || values.colors === '256' ? values.colors : detectColorMode();
const width = Number(values.width);
const height = Number(values.height);

if (!values.lab) {
  const app = new DelveApp({ savePath: values.save, seed: Number(values.seed), fresh: values.new, forget: values.forget, colorMode });
  if (values.snapshot) {
    // the snapshot shows the saved clan, if there is one (with --new a new one)
    const saved = values.new ? null : loadClan(values.save);
    process.stdout.write(`${app.snapshot(Number(values.generations), Number(values.ticks), width, height, saved)}\n`);
    process.exit(0);
  }
  requireTty();
  app.start();
} else {
  const scenario = values.scenario as ScenarioId;
  const mode = values.mode as Mode;
  if (!(scenario in SCENARIOS)) throw new Error(`Unknown scenario: ${scenario}`);
  if (!['evolve', 'champion', 'manual'].includes(mode)) throw new Error(`Unknown mode: ${mode}`);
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
    process.stdout.write(`${app.snapshot(Number(values.ticks), width, height)}\n`);
    process.exit(0);
  }
  requireTty();
  app.start();
}

function requireTty(): void {
  if (!process.stdin.isTTY || !process.stdout.isTTY) {
    console.error('Deep Delve must be started in an interactive terminal (or use --snapshot).');
    process.exit(1);
  }
}
