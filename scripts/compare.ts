/**
 * Compares saved genomes on the same never-seen maps.
 *
 *   npm run compare -- genomes/alpha-champion.json genomes/deep-champion.json
 *   npm run compare -- --maps 50 --seed 7 --versus genomes/a.json genomes/b.json
 *
 * Every genome plays in its own scenario. With `--versus` the genomes (of the
 * same scenario) also all play together in the same mine, to see who gets more
 * gold when they have to compete for it.
 */

import { readFileSync } from 'node:fs';
import { basename } from 'node:path';
import { parseArgs } from 'node:util';
import { brainShape, type Brain } from '../src/agent/brain.ts';
import { scenarioConfig, type ScenarioId } from '../src/config.ts';
import { createNetwork, encode } from '../src/nn/network.ts';
import { Rng } from '../src/rng.ts';
import { toGenomeFile } from '../src/sim/genomeFile.ts';
import { loadBrain } from '../src/sim/brainFile.ts';
import { behaviorReport, formatReport } from '../src/sim/analysis.ts';
import { Match, testMaps } from '../src/sim/evaluate.ts';

const { values, positionals } = parseArgs({
  allowPositionals: true,
  options: {
    maps: { type: 'string', default: '50' },
    seed: { type: 'string', default: '1000' },
    versus: { type: 'boolean', default: false },
    random: { type: 'string' },
  },
});

if (positionals.length === 0 && !values.random) {
  console.error('Usage: npm run compare -- [--maps N] [--seed S] [--versus] file1.json file2.json ...');
  process.exit(1);
}

const seed = Number(values.seed);
const mapCount = Number(values.maps);
const loaded = positionals.map((path) => ({ name: basename(path, '.json'), ...loadBrain(JSON.parse(readFileSync(path, 'utf8'))) }));
// --random classic|deep: a layered network with random weights (Xavier), as a baseline
if (values.random) {
  const config = scenarioConfig(values.random as ScenarioId);
  const shape = brainShape(config);
  const file = toGenomeFile(encode(createNetwork(shape, new Rng(seed))), shape, {}, config.scenario, config.sensors.MEMORY, config.sensors.VIEW);
  loaded.unshift({ name: 'random-network', ...loadBrain(file) });
}

console.log(`Comparison on ${mapCount} test maps (seed ${seed}), each dwarf alone:`);
const width = Math.max(...loaded.map((l) => l.name.length)) + 2;
for (const entry of loaded) {
  const maps = testMaps(seed, mapCount, entry.config);
  console.log(formatReport(`  ${entry.name.padEnd(width)}[${entry.config.scenario}]`, behaviorReport(entry.brain, maps, entry.config)));
}

if (values.versus) {
  const scenario = loaded[0]!.config.scenario;
  if (loaded.some((l) => l.config.scenario !== scenario)) {
    throw new Error('--versus requires genomes of the same scenario');
  }
  const config = loaded[0]!.config;
  const maps = testMaps(seed, mapCount, config);
  const gold = loaded.map(() => 0);
  const wins = loaded.map(() => 0);
  for (const map of maps) {
    // every genome gets its own brain per game (memory is per dwarf)
    const brains: Brain[] = loaded.map((l) => loadBrain(l.file).brain);
    const match = new Match(map, brains, config, loaded.map((l) => l.config.sensors));
    match.run();
    const golds = brains.map((_, i) => match.dwarf(i).gold);
    golds.forEach((g, i) => (gold[i]! += g));
    const best = Math.max(...golds);
    golds.forEach((g, i) => {
      if (g === best) wins[i]! += 1 / golds.filter((x) => x === best).length;
    });
  }
  console.log(`\nAll together in the same mine (${scenario}, ${mapCount} maps):`);
  loaded.forEach((l, i) => {
    console.log(`  ${l.name.padEnd(width)}mean gold ${(gold[i]! / mapCount).toFixed(2)}, wins ${wins[i]!.toFixed(1)}`);
  });
}
