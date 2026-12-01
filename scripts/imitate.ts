/**
 * Command-line imitation learning (phase 5).
 *
 *   npm run imitate -- --teacher genomes/alpha-champion.json --maps 30 --dagger 3 --out genomes/student.json
 *   npm run imitate -- --demos games.json --scenario classic --out genomes/student.json
 *
 * With --teacher the student learns from an evolved champion: first behavior
 * cloning on its games, then (with --dagger N) N rounds of DAgger. With
 * --demos it learns from games recorded by hand in Play mode.
 * At the end it compares teacher and student on the same new maps.
 */

import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname } from 'node:path';
import { parseArgs } from 'node:util';
import { MlpBrain } from '../src/agent/brain.ts';
import { scenarioConfig, type ScenarioId, type SimConfig } from '../src/config.ts';
import { accuracy, ImitationTrainer, parseDemoFile, recordDagger, recordTeacher, type Demo } from '../src/learn/imitation.ts';
import { encode } from '../src/nn/network.ts';
import { deriveSeed } from '../src/rng.ts';
import { behaviorReport, formatReport } from '../src/sim/analysis.ts';
import { loadBrain } from '../src/sim/brainFile.ts';
import { testMaps } from '../src/sim/evaluate.ts';
import { toGenomeFile } from '../src/sim/genomeFile.ts';
import { generateMap } from '../src/world/mapgen.ts';

const { values } = parseArgs({
  options: {
    teacher: { type: 'string' },
    demos: { type: 'string' },
    scenario: { type: 'string', default: 'classic' },
    maps: { type: 'string', default: '30' },
    dagger: { type: 'string', default: '0' },
    epochs: { type: 'string', default: '60' },
    lr: { type: 'string', default: '0.05' },
    batch: { type: 'string', default: '32' },
    seed: { type: 'string', default: '1' },
    'test-maps': { type: 'string', default: '50' },
    out: { type: 'string' },
  },
});

const seed = Number(values.seed);
const trainOptions = { epochs: Number(values.epochs), learningRate: Number(values.lr), batchSize: Number(values.batch), seed };
const pct = (v: number): string => `${(v * 100).toFixed(1)}%`;

let config: SimConfig;
let teacher: MlpBrain | null = null;
let demos: Demo[];

if (values.teacher) {
  const loaded = loadBrain(JSON.parse(readFileSync(values.teacher, 'utf8')));
  if (!(loaded.brain instanceof MlpBrain)) {
    throw new Error('The teacher must be a layered network');
  }
  teacher = loaded.brain;
  config = loaded.config;
  const maps = Array.from({ length: Number(values.maps) }, (_, i) => generateMap(deriveSeed(seed, 'imitation', i), config.world, config.map));
  demos = recordTeacher(teacher, maps, config);
  console.log(`Behavior cloning: ${demos.length} teacher decisions on ${maps.length} maps`);
} else if (values.demos) {
  config = scenarioConfig(values.scenario as ScenarioId);
  demos = parseDemoFile(JSON.parse(readFileSync(values.demos, 'utf8')), config);
  console.log(`Recorded games: ${demos.length} decisions`);
} else {
  throw new Error('Needs --teacher file.json or --demos games.json');
}

const counts = [0, 0, 0, 0, 0];
demos.forEach((d) => (counts[d.action]! += 1));
console.log(`Actions in the dataset: ${['UP', 'DOWN', 'LEFT', 'RIGHT', 'IDLE'].map((a, i) => `${a} ${pct(counts[i]! / demos.length)}`).join(', ')}`);

// holdout examples, never used for training: more games by the teacher
const holdout = teacher
  ? recordTeacher(teacher, Array.from({ length: 10 }, (_, i) => generateMap(deriveSeed(seed, 'holdout', i), config.world, config.map)), config)
  : [];

const unseen = testMaps(seed + 1000, Number(values['test-maps']), config);
if (teacher) {
  console.log(formatReport('teacher             ', behaviorReport(teacher, unseen, config)));
}

const started = performance.now();
let trainer = new ImitationTrainer(demos, config, trainOptions);
while (!trainer.done) {
  const report = trainer.train(10);
  if (report) {
    console.log(`  epoch ${String(report.epoch).padStart(3)}: loss ${report.loss.toFixed(4)}, accuracy ${pct(report.accuracy)}`);
  }
}
const describe = (label: string): void => {
  const extra = holdout.length > 0 ? `, accuracy on new games ${pct(accuracy(trainer.network, holdout))}` : '';
  console.log(`${formatReport(label, behaviorReport(trainer.brain(), unseen, config))}${extra}`);
};
describe('student (cloning)   ');

const daggerRounds = teacher ? Number(values.dagger) : 0;
for (let round = 1; round <= daggerRounds; round += 1) {
  const maps = Array.from({ length: Number(values.maps) }, (_, i) => generateMap(deriveSeed(seed, 'dagger', round, i), config.world, config.map));
  const added = recordDagger(teacher!.network, trainer.network, maps, config);
  demos = [...demos, ...added];
  // restart from the current weights and train on the whole aggregated dataset
  trainer = new ImitationTrainer(demos, config, trainOptions, trainer.network);
  while (!trainer.done) {
    trainer.train(trainOptions.epochs);
  }
  describe(`student (DAgger ${round})   `);
}
console.log(`Training time: ${((performance.now() - started) / 1000).toFixed(1)} s, ${demos.length} final examples`);

if (values.out) {
  const file = toGenomeFile(
    encode(trainer.network),
    trainer.network.shape,
    {
      savedAt: new Date().toISOString(),
      note: `imitation learning: ${values.teacher ? `teacher ${values.teacher}, DAgger ${daggerRounds}` : `games ${values.demos}`}`,
    },
    config.scenario,
    config.sensors.MEMORY,
    config.sensors.VIEW,
  );
  mkdirSync(dirname(values.out), { recursive: true });
  writeFileSync(values.out, `${JSON.stringify(file)}\n`);
  console.log(`Student saved to ${values.out}`);
}
