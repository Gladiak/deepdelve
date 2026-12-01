import { describe, expect, it } from 'vitest';
import { brainShape, mlpBrainFromGenome } from '../src/agent/brain.ts';
import { CLASSIC_CONFIG, DEEP_CONFIG } from '../src/config.ts';
import { accuracy, demoInput, ImitationTrainer, parseDemoFile, recordDagger, recordTeacher, toDemoFile } from '../src/learn/imitation.ts';
import { createNetwork, encode } from '../src/nn/network.ts';
import { Rng } from '../src/rng.ts';
import { mapsFor } from '../src/sim/evaluate.ts';

const teacherOf = (config = CLASSIC_CONFIG, seed = 1) =>
  mlpBrainFromGenome(encode(createNetwork(brainShape(config), new Rng(seed))), config);

describe('imitation learning', () => {
  it('demoInput aggiunge la memoria dell\'azione precedente', () => {
    const sensors = new Float64Array([0.5, 0.25]);
    expect(Array.from(demoInput(sensors, null, 'none'))).toEqual([0.5, 0.25]);
    expect(Array.from(demoInput(sensors, null, 'action'))).toEqual([0.5, 0.25, 0, 0, 0, 0, 0]);
    expect(Array.from(demoInput(sensors, 2, 'action'))).toEqual([0.5, 0.25, 0, 0, 1, 0, 0]);
  });

  it('registra una decisione per ogni tick dell\'insegnante', () => {
    const teacher = teacherOf();
    const maps = mapsFor(1, 0).slice(0, 2);
    const demos = recordTeacher(teacher, maps, CLASSIC_CONFIG);
    expect(demos.length).toBeGreaterThan(0);
    expect(demos[0]!.input).toHaveLength(35);
  });

  it('l\'allievo impara a imitare l\'insegnante (accuratezza alta)', () => {
    const teacher = teacherOf(CLASSIC_CONFIG, 2);
    const demos = recordTeacher(teacher, mapsFor(2, 0), CLASSIC_CONFIG);
    const trainer = new ImitationTrainer(demos, CLASSIC_CONFIG, { epochs: 40, seed: 3 });
    const first = trainer.train(1)!;
    while (!trainer.done) trainer.train(10);
    const last = trainer.history.at(-1)!;
    expect(last.loss).toBeLessThan(first.loss);
    expect(last.accuracy).toBeGreaterThan(0.9);
  });

  it('DAgger etichetta con l\'insegnante le situazioni dell\'allievo', () => {
    const teacher = teacherOf(DEEP_CONFIG, 4);
    const student = createNetwork(brainShape(DEEP_CONFIG), new Rng(5));
    const demos = recordDagger(teacher.network, student, mapsFor(3, 0, DEEP_CONFIG).slice(0, 1), DEEP_CONFIG);
    expect(demos.length).toBeGreaterThan(0);
    expect(demos[0]!.input).toHaveLength(61);
    expect(accuracy(teacher.network, demos)).toBe(1);
  });

  it('file delle partite: salva, ricarica e rifiuta scenari diversi', () => {
    const demos = [{ input: new Array(35).fill(0), action: 1 }];
    const file = JSON.parse(JSON.stringify(toDemoFile(demos, CLASSIC_CONFIG)));
    expect(parseDemoFile(file, CLASSIC_CONFIG)).toEqual(demos);
    expect(() => parseDemoFile(file, DEEP_CONFIG)).toThrow(/scenario/);
  });

  it('rifiuta la memoria "hidden"', () => {
    const hidden = { ...DEEP_CONFIG, sensors: { ...DEEP_CONFIG.sensors, MEMORY: 'hidden' as const } };
    expect(() => new ImitationTrainer([{ input: [], action: 0 }], hidden)).toThrow(/hidden/);
  });
});

describe('spiegazione della scelta (gradiente × input)', () => {
  it('rete a strati: coincide con la derivata numerica', async () => {
    const { explain } = await import('../src/agent/explain.ts');
    const { forward } = await import('../src/nn/network.ts');
    const net = createNetwork(brainShape(CLASSIC_CONFIG), new Rng(30));
    const input = Array.from({ length: 35 }, (_, i) => ((i * 37) % 11) / 10 - 0.5);
    const result = forward(net, input);
    const contributions = explain({ kind: 'mlp', network: net, forward: result }, 2);
    const eps = 1e-6;
    for (const c of contributions.slice(0, 5)) {
      const plus = [...input];
      plus[c.input]! += eps;
      const minus = [...input];
      minus[c.input]! -= eps;
      const numeric = (forward(net, plus).output[2]! - forward(net, minus).output[2]!) / (2 * eps);
      expect(c.value).toBeCloseTo(numeric * input[c.input]!, 6);
    }
  });

  it('grafo NEAT: coincide con la derivata numerica', async () => {
    const { explain } = await import('../src/agent/explain.ts');
    const { InnovationTracker, minimalGenome, mutate, NEAT } = await import('../src/neat/genome.ts');
    const { NeatBrain } = await import('../src/neat/network.ts');
    const tracker = new InnovationTracker(35, 5);
    const genome = minimalGenome(35, 5, tracker, new Rng(31));
    const rng = new Rng(32);
    for (let i = 0; i < 30; i += 1) mutate(genome, tracker, rng, { ...NEAT, ADD_NODE_PROB: 0.4 });
    const input = Float64Array.from({ length: 35 }, (_, i) => ((i * 13) % 7) / 7 - 0.4);
    const decide = (x: Float64Array) => new NeatBrain(genome, CLASSIC_CONFIG).think(x);
    const decision = decide(input);
    const contributions = explain(decision.trace, decision.actionIndex);
    const eps = 1e-6;
    for (const c of contributions.slice(0, 5)) {
      const plus = input.slice();
      plus[c.input]! += eps;
      const minus = input.slice();
      minus[c.input]! -= eps;
      const numeric = (decide(plus).outputs[decision.actionIndex]! - decide(minus).outputs[decision.actionIndex]!) / (2 * eps);
      expect(c.value).toBeCloseTo(numeric * input[c.input]!, 6);
    }
  });
});
