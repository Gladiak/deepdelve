/**
 * NEAT (NeuroEvolution of Augmenting Topologies, Stanley & Miikkulainen 2002), phase 5.
 *
 * In the fixed-layer network evolution only changes the weights. In NEAT it also
 * changes the *shape*: it starts from a minimal network (every input connected
 * directly to every action) and mutations add connections and neurons.
 *
 * The genome is a list of genes:
 *   - nodes: input, bias (always equal to 1), output, hidden
 *   - connections: from → to, weight, enabled yes/no, and an *innovation number*
 *
 * The innovation number is the key idea: every new structural connection
 * (e.g. "node 3 → node 40") receives a global number the first time it appears
 * in the population. Two genomes with the same number have the same gene
 * "by descent": this way crossover can align networks of different shapes and
 * we can measure how different two networks are (for speciation).
 *
 * Here the networks stay feed-forward (no cycles): memory, if needed,
 * comes in as an input, as for the layered network.
 */

import type { Rng } from '../rng.ts';

export type NodeKind = 'input' | 'bias' | 'hidden' | 'output';

export interface NodeGene {
  readonly id: number;
  readonly kind: NodeKind;
}

export interface ConnGene {
  readonly innovation: number;
  readonly from: number;
  readonly to: number;
  weight: number;
  enabled: boolean;
}

export interface NeatGenome {
  readonly inputs: number;
  readonly outputs: number;
  /** Sorted by id. */
  readonly nodes: NodeGene[];
  /** Sorted by innovation number. */
  readonly conns: ConnGene[];
}

export interface NeatConfig {
  /** Probability that a genome receives the weight mutation, and fraction of weights affected. */
  readonly WEIGHT_MUT_PROB: number;
  readonly WEIGHT_RATE: number;
  readonly WEIGHT_SIGMA: number;
  /** Among the mutated weights, the fraction that is redrawn from scratch instead of shifted. */
  readonly WEIGHT_RESET: number;
  readonly ADD_CONN_PROB: number;
  readonly ADD_NODE_PROB: number;
  readonly TOGGLE_PROB: number;
  /** Compatibility distance: δ = C1·E/N + C2·D/N + C3·W̄ */
  readonly C1: number;
  readonly C2: number;
  readonly C3: number;
  readonly COMPAT_THRESHOLD: number;
  /** The threshold adapts to keep roughly this number of species. */
  readonly TARGET_SPECIES: number;
  readonly THRESHOLD_STEP: number;
  readonly THRESHOLD_MIN: number;
  /** Top fraction of each species that is allowed to reproduce. */
  readonly SURVIVAL_RATE: number;
  /** Generations without improvement after which a species gets no more offspring. */
  readonly STAGNATION: number;
  readonly CROSSOVER_PROB: number;
}

export const NEAT: NeatConfig = {
  WEIGHT_MUT_PROB: 0.8,
  WEIGHT_RATE: 0.2,
  WEIGHT_SIGMA: 0.3,
  WEIGHT_RESET: 0.1,
  ADD_CONN_PROB: 0.15,
  ADD_NODE_PROB: 0.05,
  TOGGLE_PROB: 0.02,
  C1: 1,
  C2: 1,
  C3: 0.4,
  COMPAT_THRESHOLD: 1.5,
  TARGET_SPECIES: 4,
  THRESHOLD_STEP: 0.05,
  THRESHOLD_MIN: 0.05,
  SURVIVAL_RATE: 0.3,
  STAGNATION: 20,
  CROSSOVER_PROB: 0.75,
};

/**
 * Innovation registry of a run: same new structure → same number.
 * The "split" of a connection (adding a node in the middle) also always
 * receives the same node id, so two genomes that make the same mutation
 * remain alignable.
 */
export class InnovationTracker {
  private readonly connections = new Map<string, number>();
  private readonly splits = new Map<number, number>();
  private nextInnovation = 0;
  private nextNode: number;

  constructor(inputs: number, outputs: number) {
    this.nextNode = inputs + 1 + outputs;
  }

  connection(from: number, to: number): number {
    const key = `${from}>${to}`;
    let innovation = this.connections.get(key);
    if (innovation === undefined) {
      innovation = this.nextInnovation++;
      this.connections.set(key, innovation);
    }
    return innovation;
  }

  splitNode(innovation: number): number {
    let id = this.splits.get(innovation);
    if (id === undefined) {
      id = this.nextNode++;
      this.splits.set(innovation, id);
    }
    return id;
  }

  freshNode(): number {
    return this.nextNode++;
  }
}

/** Ids of the fixed nodes: inputs 0..I-1, bias I, outputs I+1..I+O. */
export function biasId(genome: { inputs: number }): number {
  return genome.inputs;
}

export function outputId(genome: { inputs: number }, index: number): number {
  return genome.inputs + 1 + index;
}

/** Minimal network: every input (and the bias) connected to every action, small random weights. */
export function minimalGenome(inputs: number, outputs: number, tracker: InnovationTracker, rng: Rng): NeatGenome {
  const nodes: NodeGene[] = [];
  for (let i = 0; i < inputs; i += 1) nodes.push({ id: i, kind: 'input' });
  nodes.push({ id: inputs, kind: 'bias' });
  for (let o = 0; o < outputs; o += 1) nodes.push({ id: inputs + 1 + o, kind: 'output' });
  const limit = Math.sqrt(6 / (inputs + 1 + outputs));
  const conns: ConnGene[] = [];
  for (let o = 0; o < outputs; o += 1) {
    for (let i = 0; i <= inputs; i += 1) {
      const to = inputs + 1 + o;
      conns.push({ innovation: tracker.connection(i, to), from: i, to, weight: rng.range(-limit, limit), enabled: true });
    }
  }
  conns.sort((a, b) => a.innovation - b.innovation);
  return { inputs, outputs, nodes, conns };
}

export function cloneGenome(genome: NeatGenome): NeatGenome {
  return {
    inputs: genome.inputs,
    outputs: genome.outputs,
    nodes: genome.nodes.map((n) => ({ ...n })),
    conns: genome.conns.map((c) => ({ ...c })),
  };
}

// ---------------------------------------------------------------------------
// Mutations
// ---------------------------------------------------------------------------

export function mutate(genome: NeatGenome, tracker: InnovationTracker, rng: Rng, config: NeatConfig = NEAT): void {
  if (rng.chance(config.WEIGHT_MUT_PROB)) {
    for (const conn of genome.conns) {
      if (rng.chance(config.WEIGHT_RATE)) {
        conn.weight = rng.chance(config.WEIGHT_RESET) ? rng.range(-1, 1) : conn.weight + rng.gaussian(0, config.WEIGHT_SIGMA);
      }
    }
  }
  if (rng.chance(config.ADD_CONN_PROB)) {
    addConnection(genome, tracker, rng);
  }
  if (rng.chance(config.ADD_NODE_PROB)) {
    addNode(genome, tracker, rng);
  }
  if (rng.chance(config.TOGGLE_PROB) && genome.conns.length > 0) {
    const conn = rng.pick(genome.conns);
    // re-enabling a connection could close a cycle: in that case it stays disabled
    conn.enabled = conn.enabled ? false : !wouldCreateCycle(genome, conn.from, conn.to, conn);
  }
}

/** New connection between two nodes not yet connected, without creating cycles. */
export function addConnection(genome: NeatGenome, tracker: InnovationTracker, rng: Rng): boolean {
  const sources = genome.nodes.filter((n) => n.kind !== 'output');
  const targets = genome.nodes.filter((n) => n.kind === 'hidden' || n.kind === 'output');
  for (let attempt = 0; attempt < 20; attempt += 1) {
    const from = rng.pick(sources).id;
    const to = rng.pick(targets).id;
    if (from === to || genome.conns.some((c) => c.from === from && c.to === to) || wouldCreateCycle(genome, from, to)) {
      continue;
    }
    insertConn(genome, { innovation: tracker.connection(from, to), from, to, weight: rng.range(-1, 1), enabled: true });
    return true;
  }
  return false;
}

/**
 * New neuron: an enabled connection a → b is "split" into a → new → b.
 * The old one is disabled; a → new gets weight 1 and new → b the old weight,
 * so at first the network behaves almost as before (the novelty has time
 * to prove itself useful).
 */
export function addNode(genome: NeatGenome, tracker: InnovationTracker, rng: Rng): boolean {
  const enabled = genome.conns.filter((c) => c.enabled);
  if (enabled.length === 0) {
    return false;
  }
  const conn = rng.pick(enabled);
  conn.enabled = false;
  let id = tracker.splitNode(conn.innovation);
  if (genome.nodes.some((n) => n.id === id)) {
    id = tracker.freshNode(); // this genome had already split the same connection
  }
  genome.nodes.push({ id, kind: 'hidden' });
  genome.nodes.sort((a, b) => a.id - b.id);
  insertConn(genome, { innovation: tracker.connection(conn.from, id), from: conn.from, to: id, weight: 1, enabled: true });
  insertConn(genome, { innovation: tracker.connection(id, conn.to), from: id, to: conn.to, weight: conn.weight, enabled: true });
  return true;
}

function insertConn(genome: NeatGenome, conn: ConnGene): void {
  genome.conns.push(conn);
  genome.conns.sort((a, b) => a.innovation - b.innovation);
}

/** true if adding from → to would create a cycle (i.e. if `from` is already reachable from `to`). */
export function wouldCreateCycle(genome: NeatGenome, from: number, to: number, ignore?: ConnGene): boolean {
  if (from === to) {
    return true;
  }
  const stack = [to];
  const seen = new Set<number>();
  while (stack.length > 0) {
    const node = stack.pop()!;
    if (node === from) {
      return true;
    }
    if (seen.has(node)) {
      continue;
    }
    seen.add(node);
    for (const c of genome.conns) {
      if (c !== ignore && c.from === node && c.enabled) {
        stack.push(c.to);
      }
    }
  }
  return false;
}

// ---------------------------------------------------------------------------
// Crossover and distance
// ---------------------------------------------------------------------------

/**
 * Crossover aligned by innovation number. `fitter` is the better
 * parent: the genes only it has (disjoint or excess) pass on to the
 * child, those both have are taken at random from one or the other.
 * A gene disabled in one parent stays disabled in 75% of cases.
 */
export function crossover(fitter: NeatGenome, other: NeatGenome, rng: Rng): NeatGenome {
  const byInnovation = new Map(other.conns.map((c) => [c.innovation, c]));
  const conns: ConnGene[] = fitter.conns.map((c) => {
    const match = byInnovation.get(c.innovation);
    if (!match) {
      return { ...c };
    }
    const source = rng.chance(0.5) ? c : match;
    const disabled = (!c.enabled || !match.enabled) && rng.chance(0.75);
    return { ...source, enabled: !disabled };
  });
  const ids = new Set<number>();
  for (const c of conns) {
    ids.add(c.from);
    ids.add(c.to);
  }
  const nodes = [...fitter.nodes, ...other.nodes.filter((n) => !fitter.nodes.some((m) => m.id === n.id))]
    .filter((n) => n.kind !== 'hidden' || ids.has(n.id))
    .sort((a, b) => a.id - b.id);
  const child: NeatGenome = { inputs: fitter.inputs, outputs: fitter.outputs, nodes, conns };
  // genes taken from different parents can, together, form a cycle: they get disabled
  for (const c of child.conns) {
    if (c.enabled && wouldCreateCycle(child, c.from, c.to, c)) {
      c.enabled = false;
    }
  }
  return child;
}

/**
 * Compatibility distance between two genomes:
 *   δ = C1·E/N + C2·D/N + C3·W̄
 * E = excess genes (beyond the other's last innovation), D = disjoint,
 * W̄ = mean weight difference of the matching genes, N = genes of the larger genome.
 */
export function compatibility(a: NeatGenome, b: NeatGenome, config: NeatConfig = NEAT): number {
  const maxA = a.conns.at(-1)?.innovation ?? -1;
  const maxB = b.conns.at(-1)?.innovation ?? -1;
  const byInnovation = new Map(b.conns.map((c) => [c.innovation, c]));
  let matching = 0;
  let weightDiff = 0;
  let disjoint = 0;
  let excess = 0;
  for (const c of a.conns) {
    const m = byInnovation.get(c.innovation);
    if (m) {
      matching += 1;
      weightDiff += Math.abs(c.weight - m.weight);
      byInnovation.delete(c.innovation);
    } else if (c.innovation > maxB) {
      excess += 1;
    } else {
      disjoint += 1;
    }
  }
  for (const c of byInnovation.values()) {
    if (c.innovation > maxA) {
      excess += 1;
    } else {
      disjoint += 1;
    }
  }
  const n = Math.max(1, a.conns.length, b.conns.length);
  return (config.C1 * excess) / n + (config.C2 * disjoint) / n + config.C3 * (matching > 0 ? weightDiff / matching : 0);
}

/** Human-readable size: hidden neurons and enabled connections. */
export function genomeSize(genome: NeatGenome): { hidden: number; connections: number } {
  return {
    hidden: genome.nodes.filter((n) => n.kind === 'hidden').length,
    connections: genome.conns.filter((c) => c.enabled).length,
  };
}
