/**
 * Evoluzione da riga di comando, senza rendering (Node 24 esegue TypeScript direttamente).
 *
 *   npm run train -- --generations 200 --seed 1 --out genomes/best.json
 *   npm run train -- --scenario deep --memory action --competitors 4
 *
 * Stampa le statistiche ogni `--every` generazioni e alla fine confronta, su
 * mappe mai viste, il migliore della prima generazione con il campione
 * dell'ultima (il migliore, sulle mappe nuove, tra gli elite).
 */

import { mkdirSync, writeFileSync } from 'node:fs';
import { dirname } from 'node:path';
import { parseArgs } from 'node:util';
import { brainShape, mlpBrainFromGenome } from '../src/agent/brain.ts';
import { SCENARIOS, scenarioConfig, type MemoryMode, type ScenarioId, type SimConfig } from '../src/config.ts';
import { Population, type GenerationResult } from '../src/evo/population.ts';
import { behaviorReport, formatReport } from '../src/sim/analysis.ts';
import { evaluateGenome, testMaps } from '../src/sim/evaluate.ts';
import { toGenomeFile } from '../src/sim/genomeFile.ts';

const { values } = parseArgs({
  options: {
    scenario: { type: 'string', default: 'classic' },
    generations: { type: 'string', default: '150' },
    seed: { type: 'string', default: '1' },
    every: { type: 'string', default: '10' },
    out: { type: 'string' },
    'test-maps': { type: 'string', default: '20' },
    // override per gli esperimenti
    population: { type: 'string' },
    'eval-maps': { type: 'string' },
    'mut-rate': { type: 'string' },
    'mut-sigma': { type: 'string' },
    elite: { type: 'string' },
    survival: { type: 'string' },
    memory: { type: 'string' },
    competitors: { type: 'string' },
  },
});

if (!(values.scenario in SCENARIOS)) {
  throw new Error(`Scenario sconosciuto: ${values.scenario} (disponibili: ${Object.keys(SCENARIOS).join(', ')})`);
}
const scenario = values.scenario as ScenarioId;
const base = scenarioConfig(scenario);
const num = (v: string | undefined, fallback: number): number => (v === undefined ? fallback : Number(v));
const memory = (values.memory ?? base.sensors.MEMORY) as MemoryMode;
if (!['none', 'action', 'hidden'].includes(memory)) {
  throw new Error(`Memoria sconosciuta: ${memory}`);
}

const config: SimConfig = {
  ...base,
  sensors: { ...base.sensors, MEMORY: memory },
  evolution: {
    ...base.evolution,
    POPULATION: num(values.population, base.evolution.POPULATION),
    EVAL_MAPS: num(values['eval-maps'], base.evolution.EVAL_MAPS),
    MUT_RATE: num(values['mut-rate'], base.evolution.MUT_RATE),
    MUT_SIGMA: num(values['mut-sigma'], base.evolution.MUT_SIGMA),
    ELITE: num(values.elite, base.evolution.ELITE),
    COMPETITORS: num(values.competitors, base.evolution.COMPETITORS),
  },
  fitness: { ...base.fitness, SURVIVAL_WEIGHT: num(values.survival, base.fitness.SURVIVAL_WEIGHT) },
};

const generations = Number(values.generations);
const runSeed = Number(values.seed);
const every = Math.max(1, Number(values.every));
const evo = config.evolution;

const population = new Population(runSeed, config);
const fmt = (v: number): string => v.toFixed(2).padStart(7);

console.log(
  `Deep Delve · ${SCENARIOS[scenario].name} · seed ${runSeed} · ${generations} generazioni · popolazione ${evo.POPULATION} · ` +
    `mappe ${evo.EVAL_MAPS} · mutazione ${evo.MUT_RATE}/${evo.MUT_SIGMA} · memoria ${memory} · nani per miniera ${evo.COMPETITORS} · ` +
    `rete [${brainShape(config).sizes.join(', ')}]`,
);
console.log(' gen |     max |   media | mediana | oro best | oro medio | esplorate best');

const started = performance.now();
let first: GenerationResult | null = null;
let last: GenerationResult | null = null;
for (let g = 0; g < generations; g += 1) {
  last = population.step();
  first ??= last;
  const s = last.stats;
  if (g % every === 0 || g === generations - 1) {
    console.log(
      `${String(s.generation).padStart(4)} | ${fmt(s.max)} | ${fmt(s.mean)} | ${fmt(s.median)} | ${fmt(s.bestGold)}  | ${fmt(s.meanGold)}   | ${fmt(s.bestExplored)}`,
    );
  }
}
const seconds = (performance.now() - started) / 1000;
console.log(`Tempo: ${seconds.toFixed(1)} s (${((seconds * 1000) / generations).toFixed(0)} ms/generazione)`);

// Mappe mai viste: il campione è il migliore, su queste, tra gli elite dell'ultima generazione
// (il primo in classifica può essere solo fortunato sulle sue mappe).
const unseen = testMaps(runSeed, Number(values['test-maps']), config);
let champion: { genome: Float64Array; fitness: number } | null = null;
if (first && last) {
  for (const candidate of last.ranked.slice(0, Math.max(1, evo.ELITE))) {
    const fitness = evaluateGenome(candidate.genome, unseen, config).fitness;
    if (!champion || fitness > champion.fitness) {
      champion = { genome: candidate.genome, fitness };
    }
  }
  console.log(`Su ${unseen.length} mappe nuove, da solo:`);
  console.log(formatReport('  migliore gen 0   ', behaviorReport(mlpBrainFromGenome(first.ranked[0]!.genome, config), unseen, config)));
  console.log(formatReport(`  campione gen ${String(last.stats.generation).padEnd(4)}`, behaviorReport(mlpBrainFromGenome(champion!.genome, config), unseen, config)));
}

if (values.out && last && champion) {
  const file = toGenomeFile(
    champion.genome,
    brainShape(config),
    {
      runSeed,
      generation: last.stats.generation,
      fitness: champion.fitness,
      savedAt: new Date().toISOString(),
      note: `npm run train -- --scenario ${scenario} --generations ${generations} --seed ${runSeed} --memory ${memory} --competitors ${evo.COMPETITORS}`,
    },
    scenario,
    memory,
  );
  mkdirSync(dirname(values.out), { recursive: true });
  writeFileSync(values.out, `${JSON.stringify(file)}\n`);
  console.log(`Genoma salvato in ${values.out}`);
}
