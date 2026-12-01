/**
 * The dwarf's brain: from perception to action.
 *
 *   sensors (+ memory) → network → 5 values, one per action → the highest wins (argmax)
 *
 * `Brain` is the interface shared by every kind of brain (this file's
 * fixed-layer network and, in phase 5, the NEAT networks). A brain can have
 * internal state (the memory), so every game uses its own.
 */

import { ACTIONS, type Action, type MemoryMode, type SimConfig } from '../config.ts';
import { argmax } from '../nn/math.ts';
import { decode, forward, type ForwardResult, type Network, type NetworkShape } from '../nn/network.ts';
import { sensorLayout } from './sensors.ts';

/** What the "visible brain" panel needs to draw a decision. */
export type BrainTrace =
  | { readonly kind: 'mlp'; readonly network: Network; readonly forward: ForwardResult }
  | {
      readonly kind: 'graph';
      /** Nodes in evaluation order, with the layer (depth) for drawing. */
      readonly nodes: ReadonlyArray<{ readonly id: number; readonly layer: number; readonly value: number; readonly kind: 'input' | 'bias' | 'hidden' | 'output' }>;
      readonly edges: ReadonlyArray<{ readonly from: number; readonly to: number; readonly weight: number }>;
    };

export interface Decision {
  readonly action: Action;
  readonly actionIndex: number;
  readonly outputs: Float64Array;
  /** The network's full input (sensors + memory). */
  readonly input: Float64Array;
  readonly trace: BrainTrace;
}

export interface Brain {
  readonly kind: 'mlp' | 'neat';
  /** Labels of the full input (sensors + memory), in the network's order. */
  readonly inputLabels: readonly string[];
  think(sensors: Float64Array): Decision;
  /** Clears the memory (start of a new game). */
  reset(): void;
}

// ---------------------------------------------------------------------------
// Memory
// ---------------------------------------------------------------------------

export function memorySize(mode: MemoryMode, hidden: number): number {
  switch (mode) {
    case 'action':
      return ACTIONS.length;
    case 'hidden':
      return hidden;
    default:
      return 0;
  }
}

export function memoryLabels(mode: MemoryMode, hidden: number): string[] {
  switch (mode) {
    case 'action':
      return ACTIONS.map((a) => `prev:${a}`);
    case 'hidden':
      return Array.from({ length: hidden }, (_, i) => `h${i + 1}(t-1)`);
    default:
      return [];
  }
}

/** Layered network shape for a configuration: [sensors + memory, hidden, 5 actions]. */
export function brainShape(config: SimConfig): NetworkShape {
  const inputs = sensorLayout(config.sensors).size + memorySize(config.sensors.MEMORY, config.hidden);
  return { sizes: [inputs, config.hidden, ACTIONS.length], activations: ['tanh', 'linear'] };
}

export function brainInputLabels(config: SimConfig): string[] {
  return [...sensorLayout(config.sensors).labels, ...memoryLabels(config.sensors.MEMORY, config.hidden)];
}

// ---------------------------------------------------------------------------
// Layered network (MLP), with optional memory
// ---------------------------------------------------------------------------

export class MlpBrain implements Brain {
  readonly kind = 'mlp';
  readonly network: Network;
  readonly memory: MemoryMode;
  readonly inputLabels: readonly string[];
  private state: Float64Array;

  constructor(network: Network, memory: MemoryMode, inputLabels: readonly string[]) {
    this.network = network;
    this.memory = memory;
    this.inputLabels = inputLabels;
    const hidden = network.shape.sizes[network.shape.sizes.length - 2] as number;
    this.state = new Float64Array(memorySize(memory, hidden));
    if (inputLabels.length !== network.shape.sizes[0]) {
      throw new RangeError(`The brain has ${network.shape.sizes[0]} inputs but ${inputLabels.length} labels`);
    }
  }

  think(sensors: Float64Array): Decision {
    const input = new Float64Array(sensors.length + this.state.length);
    input.set(sensors);
    input.set(this.state, sensors.length);
    const result = forward(this.network, input);
    const actionIndex = argmax(result.output);

    // the memory for the next tick
    if (this.memory === 'hidden') {
      this.state = result.activations[result.activations.length - 2]!.slice();
    } else if (this.memory === 'action') {
      this.state.fill(0);
      this.state[actionIndex] = 1;
    }

    return {
      action: ACTIONS[actionIndex] as Action,
      actionIndex,
      outputs: result.output,
      input,
      trace: { kind: 'mlp', network: this.network, forward: result },
    };
  }

  reset(): void {
    this.state.fill(0);
  }
}

/** Layered brain from a flat genome, with the configuration's shape and memory. */
export function mlpBrainFromGenome(genome: ArrayLike<number>, config: SimConfig): MlpBrain {
  return new MlpBrain(decode(genome, brainShape(config)), config.sensors.MEMORY, brainInputLabels(config));
}

export function mlpBrainFromNetwork(network: Network, config: SimConfig): MlpBrain {
  return new MlpBrain(network, config.sensors.MEMORY, brainInputLabels(config));
}
