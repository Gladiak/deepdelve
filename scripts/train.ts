/**
 * Evoluzione da riga di comando, senza rendering (Node 24 esegue TypeScript direttamente).
 *
 *   npm run train -- --generations 200 --seed 1 --out genomes/best.json
 *
 * Stampa le statistiche ogni `--every` generazioni e salva il genoma migliore
 * dell'ultima generazione valutata.
 */

import { mkdirSync, writeFileSync } from 'node:fs';
import { dirname } from 'node:path';
import { parseArgs } from 'node:util';
import { DEFAULT_SIM_CONFIG, type SimConfig } from '../src/config.ts';
import { Population, type GenerationResult } from '../src/evo/population.ts';
import { deriveSeed } from '../src/rng.ts';
import { goldSeeking } from '../src/sim/analysis.ts';
import { evaluateGenome } from '../src/sim/evaluate.ts';
import { toGenomeFile } from '../src/sim/genomeFile.ts';
import { generateMap } from '../src/world/mapgen.ts';

const { values } = parseArgs({
  options: {
    generations: { type: 'string', default: '150' },
    seed: { type: 'string', default: '1' },
    every: { type: 'string', default: '10' },
    out: { type: 'string' },
    // override dei parametri di evoluzione, per gli esperimenti
    population: { type: 'string' },
    'eval-maps': { type: 'string' },
    'mut-rate': { type: 'string' },
    'mut-sigma': { type: 'string' },
    elite: { type: 'string' },
  },
});

const generations = Number(values.generations);
const runSeed = Number(values.seed);
const every = Math.max(1, Number(values.every));

const base = DEFAULT_SIM_CONFIG.evolution;
const num = (v: string | undefined, fallback: number): number => (v === undefined ? fallback : Number(v));
const config: SimConfig = {
  ...DEFAULT_SIM_CONFIG,
  evolution: {
    ...base,
    POPULATION: num(values.population, base.POPULATION),
    EVAL_MAPS: num(values['eval-maps'], base.EVAL_MAPS),
    MUT_RATE: num(values['mut-rate'], base.MUT_RATE),
    MUT_SIGMA: num(values['mut-sigma'], base.MUT_SIGMA),
    ELITE: num(values.elite, base.ELITE),
  },
};

const population = new Population(runSeed, config);
const fmt = (v: number): string => v.toFixed(2).padStart(7);

const evo = config.evolution;
console.log(
  `Deep Delve · seed ${runSeed} · ${generations} generazioni · popolazione ${evo.POPULATION} · mappe ${evo.EVAL_MAPS} · mutazione ${evo.MUT_RATE}/${evo.MUT_SIGMA}`,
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

// Su 20 mappe mai viste: il migliore della prima generazione contro il "campione" dell'ultima.
// Il primo in classifica dell'ultima generazione può essere solo fortunato sulle sue 2 mappe,
// quindi il campione è il migliore, sulle mappe nuove, tra gli elite dell'ultima generazione.
const unseen = Array.from({ length: 20 }, (_, i) => generateMap(deriveSeed(runSeed, 'test-map', i)));
const report = (label: string, genome: Float64Array): number => {
  const seek = goldSeeking(genome, unseen, config);
  const fit = evaluateGenome(genome, unseen, config);
  const gold = fit.perMap.reduce((s, m) => s + m.gold, 0) / unseen.length;
  console.log(
    `${label}: fitness ${fit.fitness.toFixed(2)}, oro ${gold.toFixed(2)}/mappa, verso l'oro ${(seek.rate * 100).toFixed(0)}% dei tick con oro in vista`,
  );
  return fit.fitness;
};
let champion: { genome: Float64Array; fitness: number } | null = null;
if (first && last) {
  console.log('Su 20 mappe nuove:');
  report('  migliore gen 0       ', first.ranked[0]!.genome);
  for (const candidate of last.ranked.slice(0, config.evolution.ELITE)) {
    const fitness = evaluateGenome(candidate.genome, unseen, config).fitness;
    if (!champion || fitness > champion.fitness) {
      champion = { genome: candidate.genome, fitness };
    }
  }
  report(`  campione gen ${String(last.stats.generation).padEnd(7)}`, champion!.genome);
}

if (values.out && last && champion) {
  const file = toGenomeFile(champion.genome, config.brain, {
    runSeed,
    generation: last.stats.generation,
    fitness: champion.fitness,
    savedAt: new Date().toISOString(),
    note: `npm run train -- --generations ${generations} --seed ${runSeed}`,
  });
  mkdirSync(dirname(values.out), { recursive: true });
  writeFileSync(values.out, `${JSON.stringify(file)}\n`);
  console.log(`Genoma migliore salvato in ${values.out}`);
}
