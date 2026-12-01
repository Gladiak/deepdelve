/**
 * From a NEAT genome to a network that can be executed, and the dwarf's brain
 * that uses it.
 *
 * Without fixed layers the computation order is derived from the graph: a
 * topological sort (every node after all the nodes that feed into it). For
 * drawing, the "layer" of a node is the length of the longest path
 * from the inputs.
 */

import { brainInputLabels, memorySize, type Brain, type BrainTrace, type Decision } from '../agent/brain.ts';
import { ACTIONS, type Action, type SimConfig } from '../config.ts';
import { argmax } from '../nn/math.ts';
import { biasId, outputId, type NeatGenome, type NodeKind } from './genome.ts';

export interface CompiledNeat {
  readonly genome: NeatGenome;
  /** Position of each node in the values array (fast version of `activate`). */
  readonly index: ReadonlyMap<number, number>;
  /** For each node to compute, in order: position, is it hidden?, inputs (positions and weights). */
  readonly plan: ReadonlyArray<{ readonly at: number; readonly hidden: boolean; readonly from: Int32Array; readonly weights: Float64Array }>;
  /** Hidden and output nodes in computation order. */
  readonly order: readonly number[];
  readonly incoming: ReadonlyMap<number, ReadonlyArray<{ from: number; weight: number }>>;
  readonly layer: ReadonlyMap<number, number>;
  readonly kinds: ReadonlyMap<number, NodeKind>;
}

export function compile(genome: NeatGenome): CompiledNeat {
  const incoming = new Map<number, Array<{ from: number; weight: number }>>();
  const outgoing = new Map<number, number[]>();
  const indegree = new Map<number, number>();
  for (const n of genome.nodes) {
    incoming.set(n.id, []);
    outgoing.set(n.id, []);
    indegree.set(n.id, 0);
  }
  for (const c of genome.conns) {
    if (!c.enabled) continue;
    incoming.get(c.to)!.push({ from: c.from, weight: c.weight });
    outgoing.get(c.from)!.push(c.to);
    indegree.set(c.to, indegree.get(c.to)! + 1);
  }
  // Kahn: start from the nodes with no incoming edges (inputs, bias and isolated hidden nodes)
  const queue = genome.nodes.filter((n) => indegree.get(n.id) === 0).map((n) => n.id);
  const layer = new Map<number, number>(queue.map((id) => [id, 0]));
  const sorted: number[] = [];
  while (queue.length > 0) {
    const id = queue.shift()!;
    sorted.push(id);
    for (const to of outgoing.get(id)!) {
      layer.set(to, Math.max(layer.get(to) ?? 0, layer.get(id)! + 1));
      indegree.set(to, indegree.get(to)! - 1);
      if (indegree.get(to) === 0) queue.push(to);
    }
  }
  if (sorted.length !== genome.nodes.length) {
    throw new Error('The NEAT genome contains a cycle');
  }
  const kinds = new Map(genome.nodes.map((n) => [n.id, n.kind]));
  const order = sorted.filter((id) => kinds.get(id) === 'hidden' || kinds.get(id) === 'output');
  // isolated hidden nodes with no inputs: layer 1, not 0 (they are not inputs)
  for (const n of genome.nodes) {
    if (n.kind === 'hidden' && (layer.get(n.id) ?? 0) === 0) layer.set(n.id, 1);
  }
  const index = new Map(genome.nodes.map((n, i) => [n.id, i]));
  const plan = order.map((id) => {
    const ins = incoming.get(id)!;
    return {
      at: index.get(id)!,
      hidden: kinds.get(id) === 'hidden',
      from: Int32Array.from(ins, (c) => index.get(c.from)!),
      weights: Float64Array.from(ins, (c) => c.weight),
    };
  });
  return { genome, index, plan, order, incoming, layer, kinds };
}

/**
 * Like `activate`, but with an array instead of the map (much faster):
 * values[index.get(id)] is the value of node `id`.
 */
export function activateFast(net: CompiledNeat, input: ArrayLike<number>): Float64Array {
  const { genome } = net;
  if (input.length !== genome.inputs) {
    throw new RangeError(`The NEAT network expects ${genome.inputs} inputs, got ${input.length}`);
  }
  const values = new Float64Array(genome.nodes.length);
  for (let i = 0; i < genome.inputs; i += 1) values[net.index.get(i)!] = input[i] as number;
  values[net.index.get(biasId(genome))!] = 1;
  for (const step of net.plan) {
    let sum = 0;
    for (let k = 0; k < step.from.length; k += 1) {
      sum += (step.weights[k] as number) * (values[step.from[k] as number] as number);
    }
    values[step.at] = step.hidden ? Math.tanh(sum) : sum;
  }
  return values;
}

/** Computes all nodes: inputs = given vector, bias = 1, hidden tanh, linear outputs. */
export function activate(net: CompiledNeat, input: ArrayLike<number>): Map<number, number> {
  const { genome } = net;
  if (input.length !== genome.inputs) {
    throw new RangeError(`The NEAT network expects ${genome.inputs} inputs, got ${input.length}`);
  }
  const values = new Map<number, number>();
  for (let i = 0; i < genome.inputs; i += 1) values.set(i, input[i] as number);
  values.set(biasId(genome), 1);
  for (const id of net.order) {
    let sum = 0;
    for (const { from, weight } of net.incoming.get(id)!) {
      sum += weight * (values.get(from) ?? 0);
    }
    values.set(id, net.kinds.get(id) === 'hidden' ? Math.tanh(sum) : sum);
  }
  return values;
}

/** NEAT brain: same interface as the layered network, memory "none" or "action". */
export class NeatBrain implements Brain {
  readonly kind = 'neat';
  readonly net: CompiledNeat;
  readonly inputLabels: readonly string[];
  private readonly memory: number;
  private state: Float64Array;

  constructor(genome: NeatGenome, config: SimConfig) {
    if (config.sensors.MEMORY === 'hidden') {
      throw new Error('NEAT here supports memory "none" or "action" only');
    }
    this.net = compile(genome);
    this.inputLabels = brainInputLabels(config);
    this.memory = memorySize(config.sensors.MEMORY, config.hidden);
    this.state = new Float64Array(this.memory);
    if (this.inputLabels.length !== genome.inputs) {
      throw new RangeError(`The NEAT genome has ${genome.inputs} inputs, the scenario expects ${this.inputLabels.length}`);
    }
  }

  get genome(): NeatGenome {
    return this.net.genome;
  }

  think(sensors: Float64Array): Decision {
    const input = new Float64Array(sensors.length + this.state.length);
    input.set(sensors);
    input.set(this.state, sensors.length);
    const values = activateFast(this.net, input);
    const valueOf = (id: number): number => values[this.net.index.get(id)!] ?? 0;
    const outputs = Float64Array.from({ length: this.net.genome.outputs }, (_, o) => valueOf(outputId(this.net.genome, o)));
    const actionIndex = argmax(outputs);
    if (this.memory > 0) {
      this.state.fill(0);
      this.state[actionIndex] = 1;
    }
    const trace: BrainTrace = {
      kind: 'graph',
      nodes: this.net.genome.nodes.map((n) => ({ id: n.id, layer: this.net.layer.get(n.id) ?? 0, value: valueOf(n.id), kind: n.kind })),
      edges: this.net.genome.conns.filter((c) => c.enabled).map((c) => ({ from: c.from, to: c.to, weight: c.weight })),
    };
    return { action: ACTIONS[actionIndex] as Action, actionIndex, outputs, input, trace };
  }

  reset(): void {
    this.state.fill(0);
  }

  /** The graph without activations, to show it before the first tick. */
  idleTrace(): BrainTrace {
    return {
      kind: 'graph',
      nodes: this.net.genome.nodes.map((n) => ({ id: n.id, layer: this.net.layer.get(n.id) ?? 0, value: 0, kind: n.kind })),
      edges: this.net.genome.conns.filter((c) => c.enabled).map((c) => ({ from: c.from, to: c.to, weight: c.weight })),
    };
  }
}
