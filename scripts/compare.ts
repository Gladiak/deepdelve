/**
 * Confronto tra genomi salvati, sulle stesse mappe mai viste.
 *
 *   npm run compare -- genomes/alpha-champion.json genomes/deep-champion.json
 *   npm run compare -- --maps 50 --seed 7 --versus genomes/a.json genomes/b.json
 *
 * Ogni genoma gioca nel proprio scenario. Con `--versus` i genomi (dello stesso
 * scenario) giocano anche tutti insieme nella stessa miniera, per vedere chi
 * prende più oro quando bisogna contenderselo.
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
  console.error('Uso: npm run compare -- [--maps N] [--seed S] [--versus] file1.json file2.json ...');
  process.exit(1);
}

const seed = Number(values.seed);
const mapCount = Number(values.maps);
const loaded = positionals.map((path) => ({ name: basename(path, '.json'), ...loadBrain(JSON.parse(readFileSync(path, 'utf8'))) }));
// --random classic|deep: una rete a strati con pesi casuali (Xavier), come riferimento
if (values.random) {
  const config = scenarioConfig(values.random as ScenarioId);
  const shape = brainShape(config);
  const file = toGenomeFile(encode(createNetwork(shape, new Rng(seed))), shape, {}, config.scenario, config.sensors.MEMORY, config.sensors.VIEW);
  loaded.unshift({ name: 'rete-casuale', ...loadBrain(file) });
}

console.log(`Confronto su ${mapCount} mappe di prova (seed ${seed}), ogni nano da solo:`);
const width = Math.max(...loaded.map((l) => l.name.length)) + 2;
for (const entry of loaded) {
  const maps = testMaps(seed, mapCount, entry.config);
  console.log(formatReport(`  ${entry.name.padEnd(width)}[${entry.config.scenario}]`, behaviorReport(entry.brain, maps, entry.config)));
}

if (values.versus) {
  const scenario = loaded[0]!.config.scenario;
  if (loaded.some((l) => l.config.scenario !== scenario)) {
    throw new Error('--versus richiede genomi dello stesso scenario');
  }
  const config = loaded[0]!.config;
  const maps = testMaps(seed, mapCount, config);
  const gold = loaded.map(() => 0);
  const wins = loaded.map(() => 0);
  for (const map of maps) {
    // ogni genoma ha un cervello suo per partita (la memoria è per-nano)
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
  console.log(`\nTutti insieme nella stessa miniera (${scenario}, ${mapCount} mappe):`);
  loaded.forEach((l, i) => {
    console.log(`  ${l.name.padEnd(width)}oro medio ${(gold[i]! / mapCount).toFixed(2)}, vittorie ${wins[i]!.toFixed(1)}`);
  });
}
