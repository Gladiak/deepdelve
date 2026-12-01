import { describe, expect, it } from 'vitest';
import { CLASSIC_CONFIG, DEEP_CONFIG, type SimConfig } from '../src/config.ts';
import { loadBrain } from '../src/sim/brainFile.ts';
import { mapsFor, Match } from '../src/sim/evaluate.ts';
import {
  addConnection,
  addNode,
  compatibility,
  crossover,
  InnovationTracker,
  minimalGenome,
  mutate,
  NEAT,
  wouldCreateCycle,
  type NeatGenome,
} from '../src/neat/genome.ts';
import { activate, activateFast, compile, NeatBrain } from '../src/neat/network.ts';
import { NeatPopulation } from '../src/neat/population.ts';
import { parseNeatFile, toNeatFile } from '../src/neat/file.ts';
import { Rng } from '../src/rng.ts';

/** Genoma minimo 2 input → 1 output, con pesi fissati a mano. */
function tiny(): { genome: NeatGenome; tracker: InnovationTracker } {
  const tracker = new InnovationTracker(2, 1);
  const genome = minimalGenome(2, 1, tracker, new Rng(1));
  genome.conns.forEach((c, i) => (c.weight = [0.5, -1, 0.2][i]!)); // in0, in1, bias → out
  return { genome, tracker };
}

describe('NEAT: genoma', () => {
  it('la rete minima collega ogni input e il bias a ogni output', () => {
    const tracker = new InnovationTracker(35, 5);
    const genome = minimalGenome(35, 5, tracker, new Rng(2));
    expect(genome.conns).toHaveLength(36 * 5);
    expect(genome.nodes.filter((n) => n.kind === 'hidden')).toHaveLength(0);
  });

  it('stessa struttura nuova → stesso numero di innovazione', () => {
    const tracker = new InnovationTracker(2, 1);
    expect(tracker.connection(0, 5)).toBe(tracker.connection(0, 5));
    expect(tracker.connection(0, 5)).not.toBe(tracker.connection(1, 5));
    expect(tracker.splitNode(7)).toBe(tracker.splitNode(7));
  });

  it('attivazione: output lineare = somma pesata di input e bias', () => {
    const { genome } = tiny();
    const values = activate(compile(genome), [1, 1]);
    expect(values.get(3)).toBeCloseTo(0.5 * 1 - 1 * 1 + 0.2 * 1);
  });

  it('aggiungere un nodo spezza una connessione e all\'inizio cambia poco il comportamento', () => {
    const { genome, tracker } = tiny();
    const before = activate(compile(genome), [0.3, -0.2]).get(3)!;
    expect(addNode(genome, tracker, new Rng(3))).toBe(true);
    expect(genome.nodes.filter((n) => n.kind === 'hidden')).toHaveLength(1);
    expect(genome.conns.filter((c) => !c.enabled)).toHaveLength(1);
    const after = activate(compile(genome), [0.3, -0.2]).get(3)!;
    // il nuovo neurone applica tanh: per valori piccoli tanh(x) ≈ x
    expect(Math.abs(after - before)).toBeLessThan(0.1);
  });

  it('le nuove connessioni non creano cicli', () => {
    const { genome, tracker } = tiny();
    const rng = new Rng(4);
    for (let i = 0; i < 30; i += 1) {
      addNode(genome, tracker, rng);
      addConnection(genome, tracker, rng);
    }
    expect(() => compile(genome)).not.toThrow();
    const hidden = genome.nodes.filter((n) => n.kind === 'hidden').map((n) => n.id);
    const link = genome.conns.find((c) => c.enabled && hidden.includes(c.from) && hidden.includes(c.to));
    if (link) {
      expect(wouldCreateCycle(genome, link.to, link.from)).toBe(true);
    }
  });

  it('crossover: i geni in comune si allineano per innovazione, i disgiunti vengono dal migliore', () => {
    const { genome: a, tracker } = tiny();
    const b = structuredClone(a);
    addNode(a, tracker, new Rng(5)); // a ha geni in più
    const child = crossover(a, b, new Rng(6));
    expect(child.conns.map((c) => c.innovation)).toEqual(a.conns.map((c) => c.innovation));
    const reverse = crossover(b, a, new Rng(6));
    expect(reverse.conns.map((c) => c.innovation)).toEqual(b.conns.map((c) => c.innovation));
  });

  it('compatibilità: 0 con se stesso, cresce con le differenze strutturali', () => {
    const { genome: a, tracker } = tiny();
    const b = structuredClone(a);
    expect(compatibility(a, a)).toBe(0);
    addNode(b, tracker, new Rng(7));
    addNode(b, tracker, new Rng(8));
    expect(compatibility(a, b)).toBeGreaterThan(0.5);
  });

  it('la versione veloce dell\'attivazione dà gli stessi valori', () => {
    const tracker = new InnovationTracker(6, 2);
    const genome = minimalGenome(6, 2, tracker, new Rng(13));
    const rng = new Rng(14);
    for (let i = 0; i < 40; i += 1) mutate(genome, tracker, rng, { ...NEAT, ADD_NODE_PROB: 0.3, ADD_CONN_PROB: 0.5 });
    const net = compile(genome);
    const input = [0.1, -0.4, 1, 0, 0.7, -1];
    const slow = activate(net, input);
    const fast = activateFast(net, input);
    for (const n of genome.nodes) {
      expect(fast[net.index.get(n.id)!]).toBeCloseTo(slow.get(n.id)!, 12);
    }
  });

  it('mutate mantiene la rete eseguibile', () => {
    const tracker = new InnovationTracker(35, 5);
    const genome = minimalGenome(35, 5, tracker, new Rng(9));
    const rng = new Rng(10);
    for (let i = 0; i < 200; i += 1) mutate(genome, tracker, rng);
    expect(() => compile(genome)).not.toThrow();
  });
});

describe('NEAT: cervello e popolazione', () => {
  const small: SimConfig = { ...CLASSIC_CONFIG, evolution: { ...CLASSIC_CONFIG.evolution, POPULATION: 30, EVAL_MAPS: 2 } };

  it('il cervello NEAT gioca e produce una traccia a grafo', () => {
    const tracker = new InnovationTracker(35, 5);
    const brain = new NeatBrain(minimalGenome(35, 5, tracker, new Rng(11)), CLASSIC_CONFIG);
    const match = new Match(mapsFor(1, 0)[0]!, [brain]);
    match.step();
    const trace = match.last[0]!.decision.trace;
    expect(trace.kind).toBe('graph');
    match.run();
    expect(match.done).toBe(true);
  });

  it('memoria "action" nel profondo: 61 input', () => {
    const tracker = new InnovationTracker(61, 5);
    const brain = new NeatBrain(minimalGenome(61, 5, tracker, new Rng(12)), DEEP_CONFIG);
    expect(brain.inputLabels).toHaveLength(61);
  });

  it('la popolazione è riproducibile e mantiene la dimensione', () => {
    const run = (): number[] => {
      const pop = new NeatPopulation(5, small);
      return [pop.step(), pop.step(), pop.step()].map((r) => r.stats.max);
    };
    const a = run();
    expect(a).toEqual(run());
    const pop = new NeatPopulation(5, small);
    pop.step();
    expect(pop.individuals).toHaveLength(30);
  });

  it('file NEAT: salva, ricarica e gioca uguale', () => {
    const pop = new NeatPopulation(6, small);
    const { ranked } = pop.step();
    const file = JSON.parse(JSON.stringify(toNeatFile(ranked[0]!.genome, small, { generation: 0 })));
    expect(parseNeatFile(file).genome.conns).toHaveLength(ranked[0]!.genome.conns.length);
    const loaded = loadBrain(file);
    expect(loaded.brain.kind).toBe('neat');
    const map = mapsFor(6, 0)[0]!;
    const original = new Match(map, [new NeatBrain(ranked[0]!.genome, small)]);
    const copy = new Match(map, [loaded.brain]);
    original.run();
    copy.run();
    expect(copy.dwarf().gold).toBe(original.dwarf().gold);
    expect(copy.world.tick).toBe(original.world.tick);
  });
});
