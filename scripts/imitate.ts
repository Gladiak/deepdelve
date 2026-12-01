/**
 * Imitation learning da riga di comando (fase 5).
 *
 *   npm run imitate -- --teacher genomes/alpha-champion.json --maps 30 --dagger 3 --out genomes/student.json
 *   npm run imitate -- --demos partite.json --scenario classic --out genomes/allievo.json
 *
 * Con --teacher l'allievo impara da un campione evoluto: prima behavior
 * cloning sulle sue partite, poi (con --dagger N) N giri di DAgger. Con
 * --demos impara da partite registrate a mano nella modalità Gioca.
 * Alla fine confronta insegnante e allievo sulle stesse mappe nuove.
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
    throw new Error('L\'insegnante deve essere una rete a strati');
  }
  teacher = loaded.brain;
  config = loaded.config;
  const maps = Array.from({ length: Number(values.maps) }, (_, i) => generateMap(deriveSeed(seed, 'imitation', i), config.world, config.map));
  demos = recordTeacher(teacher, maps, config);
  console.log(`Behavior cloning: ${demos.length} decisioni dell'insegnante su ${maps.length} mappe`);
} else if (values.demos) {
  config = scenarioConfig(values.scenario as ScenarioId);
  demos = parseDemoFile(JSON.parse(readFileSync(values.demos, 'utf8')), config);
  console.log(`Partite registrate: ${demos.length} decisioni`);
} else {
  throw new Error('Serve --teacher file.json oppure --demos partite.json');
}

const counts = [0, 0, 0, 0, 0];
demos.forEach((d) => (counts[d.action]! += 1));
console.log(`Azioni nel dataset: ${['UP', 'DOWN', 'LEFT', 'RIGHT', 'IDLE'].map((a, i) => `${a} ${pct(counts[i]! / demos.length)}`).join(', ')}`);

// esempi di controllo, mai usati per allenare: altre partite dell'insegnante
const holdout = teacher
  ? recordTeacher(teacher, Array.from({ length: 10 }, (_, i) => generateMap(deriveSeed(seed, 'holdout', i), config.world, config.map)), config)
  : [];

const unseen = testMaps(seed + 1000, Number(values['test-maps']), config);
if (teacher) {
  console.log(formatReport('insegnante          ', behaviorReport(teacher, unseen, config)));
}

const started = performance.now();
let trainer = new ImitationTrainer(demos, config, trainOptions);
while (!trainer.done) {
  const report = trainer.train(10);
  if (report) {
    console.log(`  epoca ${String(report.epoch).padStart(3)}: loss ${report.loss.toFixed(4)}, accuratezza ${pct(report.accuracy)}`);
  }
}
const describe = (label: string): void => {
  const extra = holdout.length > 0 ? `, accuratezza su partite nuove ${pct(accuracy(trainer.network, holdout))}` : '';
  console.log(`${formatReport(label, behaviorReport(trainer.brain(), unseen, config))}${extra}`);
};
describe('allievo (cloning)   ');

const daggerRounds = teacher ? Number(values.dagger) : 0;
for (let round = 1; round <= daggerRounds; round += 1) {
  const maps = Array.from({ length: Number(values.maps) }, (_, i) => generateMap(deriveSeed(seed, 'dagger', round, i), config.world, config.map));
  const added = recordDagger(teacher!.network, trainer.network, maps, config);
  demos = [...demos, ...added];
  // si riparte dai pesi attuali e si allena su tutto il dataset aggregato
  trainer = new ImitationTrainer(demos, config, trainOptions, trainer.network);
  while (!trainer.done) {
    trainer.train(trainOptions.epochs);
  }
  describe(`allievo (DAgger ${round})   `);
}
console.log(`Tempo di addestramento: ${((performance.now() - started) / 1000).toFixed(1)} s, ${demos.length} esempi finali`);

if (values.out) {
  const file = toGenomeFile(
    encode(trainer.network),
    trainer.network.shape,
    {
      savedAt: new Date().toISOString(),
      note: `imitation learning: ${values.teacher ? `insegnante ${values.teacher}, DAgger ${daggerRounds}` : `partite ${values.demos}`}`,
    },
    config.scenario,
    config.sensors.MEMORY,
    config.sensors.VIEW,
  );
  mkdirSync(dirname(values.out), { recursive: true });
  writeFileSync(values.out, `${JSON.stringify(file)}\n`);
  console.log(`Allievo salvato in ${values.out}`);
}
