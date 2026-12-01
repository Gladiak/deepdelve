/**
 * Command-line evolution, no rendering (Node 24 runs TypeScript directly).
 *
 *   npm run train -- --generations 200 --seed 1 --out genomes/best.json
 *   npm run train -- --scenario deep --memory action --competitors 4
 *   npm run train -- --algo neat --generations 300
 *
 * Prints the statistics every `--every` generations and at the end compares,
 * on never-seen maps, the best of the first generation with the champion of
 * the last one (the best among the elite on the new maps).
 */

import { mkdirSync, writeFileSync } from 'node:fs';
import { dirname } from 'node:path';
import { parseArgs } from 'node:util';
import { brainShape, mlpBrainFromGenome, type Brain } from '../src/agent/brain.ts';
import { SCENARIOS, scenarioConfig, type MemoryMode, type ScenarioId, type SimConfig, type ViewMode } from '../src/config.ts';
import { Population, type GenerationStats } from '../src/evo/population.ts';
import type { NeatGenome } from '../src/neat/genome.ts';
import { toNeatFile } from '../src/neat/file.ts';
import { NeatBrain } from '../src/neat/network.ts';
import { NeatPopulation, type NeatGenerationStats } from '../src/neat/population.ts';
import type { GenomeMeta } from '../src/sim/genomeFile.ts';
import { behaviorReport, formatReport } from '../src/sim/analysis.ts';
import { evaluateBrain, testMaps } from '../src/sim/evaluate.ts';
import { toGenomeFile } from '../src/sim/genomeFile.ts';

const { values } = parseArgs({
  options: {
    scenario: { type: 'string', default: 'classic' },
    generations: { type: 'string', default: '150' },
    seed: { type: 'string', default: '1' },
    every: { type: 'string', default: '10' },
    out: { type: 'string' },
    'test-maps': { type: 'string', default: '20' },
    // overrides for experiments
    population: { type: 'string' },
    'eval-maps': { type: 'string' },
    'mut-rate': { type: 'string' },
    'mut-sigma': { type: 'string' },
    elite: { type: 'string' },
    survival: { type: 'string' },
    memory: { type: 'string' },
    competitors: { type: 'string' },
    view: { type: 'string' },
    crossover: { type: 'string' },
    algo: { type: 'string', default: 'mlp' },
  },
});

if (!(values.scenario in SCENARIOS)) {
  throw new Error(`Unknown scenario: ${values.scenario} (available: ${Object.keys(SCENARIOS).join(', ')})`);
}
const scenario = values.scenario as ScenarioId;
const base = scenarioConfig(scenario);
const num = (v: string | undefined, fallback: number): number => (v === undefined ? fallback : Number(v));
const memory = (values.memory ?? base.sensors.MEMORY) as MemoryMode;
if (!['none', 'action', 'hidden'].includes(memory)) {
  throw new Error(`Unknown memory: ${memory}`);
}

const view = (values.view ?? base.sensors.VIEW) as ViewMode;
if (!['grid3', 'grid5', 'rays'].includes(view)) {
  throw new Error(`Unknown view: ${view}`);
}
const crossover = (values.crossover ?? base.evolution.CROSSOVER) as 'uniform' | 'onePoint';

const config: SimConfig = {
  ...base,
  sensors: { ...base.sensors, MEMORY: memory, VIEW: view },
  evolution: {
    ...base.evolution,
    POPULATION: num(values.population, base.evolution.POPULATION),
    EVAL_MAPS: num(values['eval-maps'], base.evolution.EVAL_MAPS),
    MUT_RATE: num(values['mut-rate'], base.evolution.MUT_RATE),
    MUT_SIGMA: num(values['mut-sigma'], base.evolution.MUT_SIGMA),
    ELITE: num(values.elite, base.evolution.ELITE),
    COMPETITORS: num(values.competitors, base.evolution.COMPETITORS),
    CROSSOVER: crossover,
  },
  fitness: { ...base.fitness, SURVIVAL_WEIGHT: num(values.survival, base.fitness.SURVIVAL_WEIGHT) },
};

const generations = Number(values.generations);
const runSeed = Number(values.seed);
const every = Math.max(1, Number(values.every));
const evo = config.evolution;

const algo = values.algo === 'neat' ? 'neat' : 'mlp';

/** Any candidate (layered network or NEAT): how to make it play and how to save it. */
interface Candidate {
  readonly brain: () => Brain;
  readonly file: (meta: GenomeMeta) => unknown;
}

const mlpCandidate = (genome: Float64Array): Candidate => ({
  brain: () => mlpBrainFromGenome(genome, config),
  file: (meta) => toGenomeFile(genome, brainShape(config), meta, scenario, memory, view),
});
const neatCandidate = (genome: NeatGenome): Candidate => ({
  brain: () => new NeatBrain(genome, config),
  file: (meta) => toNeatFile(genome, config, meta),
});

const population = algo === 'neat' ? new NeatPopulation(runSeed, config) : new Population(runSeed, config);
const fmt = (v: number): string => v.toFixed(2).padStart(7);

console.log(
  `Deep Delve · ${SCENARIOS[scenario].name} · ${algo === 'neat' ? 'NEAT' : 'layered network'} · seed ${runSeed} · ${generations} generations · population ${evo.POPULATION} · ` +
    `maps ${evo.EVAL_MAPS} · memory ${memory} · view ${view} · dwarves per mine ${evo.COMPETITORS} · ` +
    (algo === 'neat' ? `inputs ${brainShape(config).sizes[0]}` : `mutation ${evo.MUT_RATE}/${evo.MUT_SIGMA} · crossover ${crossover} · network [${brainShape(config).sizes.join(', ')}]`),
);
console.log(` gen |     max |    mean |  median | best gold | mean gold | best explored${algo === 'neat' ? ' | species |   hidden | conn.' : ''}`);

type AnyResult = { stats: GenerationStats; ranked: ReadonlyArray<{ genome: Float64Array | NeatGenome; fitness: number }> };
const started = performance.now();
let first: AnyResult | null = null;
let last: AnyResult | null = null;
for (let g = 0; g < generations; g += 1) {
  last = population.step();
  first ??= last;
  const s = last.stats;
  if (g % every === 0 || g === generations - 1) {
    const neatInfo = 'species' in s ? ` | ${String((s as NeatGenerationStats).species).padStart(6)} | ${String((s as NeatGenerationStats).bestHidden).padStart(8)} | ${String((s as NeatGenerationStats).bestConnections).padStart(5)}` : '';
    console.log(
      `${String(s.generation).padStart(4)} | ${fmt(s.max)} | ${fmt(s.mean)} | ${fmt(s.median)} | ${fmt(s.bestGold)}  | ${fmt(s.meanGold)}   | ${fmt(s.bestExplored)}${neatInfo}`,
    );
  }
}
const seconds = (performance.now() - started) / 1000;
console.log(`Time: ${seconds.toFixed(1)} s (${((seconds * 1000) / generations).toFixed(0)} ms/generation)`);

const asCandidate = (genome: Float64Array | NeatGenome): Candidate =>
  genome instanceof Float64Array ? mlpCandidate(genome) : neatCandidate(genome);

// Never-seen maps: the champion is the best on these among the top of the last generation
// (the first in the ranking may just have been lucky on its own maps).
const unseen = testMaps(runSeed, Number(values['test-maps']), config);
let champion: { candidate: Candidate; fitness: number } | null = null;
if (first && last) {
  for (const ranked of last.ranked.slice(0, Math.max(1, evo.ELITE))) {
    const candidate = asCandidate(ranked.genome);
    const fitness = evaluateBrain(candidate.brain(), unseen, config).fitness;
    if (!champion || fitness > champion.fitness) {
      champion = { candidate, fitness };
    }
  }
  console.log(`On ${unseen.length} new maps, alone:`);
  console.log(formatReport('  best gen 0       ', behaviorReport(asCandidate(first.ranked[0]!.genome).brain(), unseen, config)));
  console.log(formatReport(`  champion gen ${String(last.stats.generation).padEnd(4)}`, behaviorReport(champion!.candidate.brain(), unseen, config)));
}

if (values.out && last && champion) {
  const file = champion.candidate.file({
    runSeed,
    generation: last.stats.generation,
    fitness: champion.fitness,
    savedAt: new Date().toISOString(),
    note: `npm run train -- --algo ${algo} --scenario ${scenario} --generations ${generations} --seed ${runSeed} --memory ${memory} --view ${view} --competitors ${evo.COMPETITORS}`,
  });
  mkdirSync(dirname(values.out), { recursive: true });
  writeFileSync(values.out, `${JSON.stringify(file)}\n`);
  console.log(`Genome saved to ${values.out}`);
}
