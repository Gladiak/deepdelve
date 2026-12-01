/**
 * Imitation learning (phase 5): instead of evolving a brain by trial and error,
 * we train it with backpropagation to *imitate* someone who already plays:
 * a person (matches recorded in Play mode) or an evolved champion.
 *
 * It is a classification problem: given the network's input (sensors +
 * memory), which of the 5 actions is the right one? We use cross-entropy over
 * softmax and mini-batch gradient descent.
 *
 *   - behavior cloning: record the teacher's matches and learn from them
 *   - DAgger: let the student play, ask the teacher what it would have done
 *     in the situations the student ended up in, and add that to the dataset.
 *     This is needed because the student makes mistakes, ends up in situations the teacher
 *     has never seen, and there it does not know what to do (distribution shift)
 */

import { brainInputLabels, brainShape, MlpBrain, mlpBrainFromNetwork } from '../agent/brain.ts';
import { readSensors } from '../agent/sensors.ts';
import { ACTIONS, type MemoryMode, type ScenarioId, type SimConfig } from '../config.ts';
import { argmax } from '../nn/math.ts';
import { createNetwork, forward, type Network } from '../nn/network.ts';
import { accumulateGradients, applyGradients, backward, softmaxCrossEntropy, zeroGradients } from '../nn/train.ts';
import { Rng } from '../rng.ts';
import { Match } from '../sim/evaluate.ts';
import type { GeneratedMap } from '../world/mapgen.ts';
import { stepWorld, isOver, createWorld } from '../world/world.ts';

export interface Demo {
  /** Full network input (sensors + memory). */
  readonly input: number[];
  /** Index of the chosen action (in ACTIONS). */
  readonly action: number;
}

export const DEMOS_FORMAT = 'deep-delve-demos';

export interface DemoFile {
  readonly format: typeof DEMOS_FORMAT;
  readonly version: 1;
  readonly scenario: ScenarioId;
  readonly memory: MemoryMode;
  readonly demos: Demo[];
}

/** Imitation works with memory "none" or "action": the hidden state of a network that does not exist yet cannot be recorded. */
export function imitationSupported(config: SimConfig): boolean {
  return config.sensors.MEMORY !== 'hidden';
}

/** Network input given what the dwarf sees and its previous action (null on the first tick). */
export function demoInput(sensors: Float64Array, previousAction: number | null, memory: MemoryMode): Float64Array {
  const extra = memory === 'action' ? ACTIONS.length : 0;
  const input = new Float64Array(sensors.length + extra);
  input.set(sensors);
  if (memory === 'action' && previousAction !== null) {
    input[sensors.length + previousAction] = 1;
  }
  return input;
}

/** Behavior cloning: the teacher plays alone on each map, and every decision it makes is recorded. */
export function recordTeacher(teacher: MlpBrain, maps: readonly GeneratedMap[], config: SimConfig): Demo[] {
  const demos: Demo[] = [];
  for (const map of maps) {
    const match = new Match(map, [teacher], config);
    while (match.step()) {
      const record = match.last[0];
      if (record && record.tick === match.world.tick - 1) {
        demos.push({ input: Array.from(record.decision.input), action: record.decision.actionIndex });
      }
    }
  }
  return demos;
}

/**
 * DAgger: the student plays; in every situation it encounters, the teacher
 * is asked which action it would have chosen, *with the same memory
 * as the student* (the action actually performed on the previous tick).
 */
export function recordDagger(teacher: Network, student: Network, maps: readonly GeneratedMap[], config: SimConfig): Demo[] {
  const demos: Demo[] = [];
  const memory = config.sensors.MEMORY;
  for (const map of maps) {
    const world = createWorld(map, 1, config.world);
    const dwarf = world.dwarves[0]!;
    let previous: number | null = null;
    while (!isOver(world)) {
      const input = demoInput(readSensors(world, dwarf, config.sensors), previous, memory);
      const label = argmax(forward(teacher, input).output);
      demos.push({ input: Array.from(input), action: label });
      const played = argmax(forward(student, input).output);
      stepWorld(world, [ACTIONS[played]!]);
      previous = played;
    }
  }
  return demos;
}

export interface TrainOptions {
  readonly epochs: number;
  readonly learningRate: number;
  readonly batchSize: number;
  readonly seed: number;
}

export const DEFAULT_TRAIN_OPTIONS: TrainOptions = { epochs: 60, learningRate: 0.05, batchSize: 32, seed: 1 };

export interface EpochReport {
  readonly epoch: number;
  readonly loss: number;
  /** Fraction of examples in which the most likely action is the teacher's. */
  readonly accuracy: number;
}

/**
 * Mini-batch training, one epoch at a time (so the UI can show
 * progress without freezing). Each epoch shuffles the examples, splits them into
 * batches and takes one gradient descent step per batch.
 */
export class ImitationTrainer {
  readonly network: Network;
  readonly config: SimConfig;
  readonly history: EpochReport[] = [];
  private readonly demos: readonly Demo[];
  private readonly options: TrainOptions;
  private readonly rng: Rng;

  constructor(demos: readonly Demo[], config: SimConfig, options: Partial<TrainOptions> = {}, initial?: Network) {
    if (!imitationSupported(config)) {
      throw new Error('Imitation does not support memory "hidden"');
    }
    if (demos.length === 0) {
      throw new Error('No examples to imitate');
    }
    this.config = config;
    this.demos = demos;
    this.options = { ...DEFAULT_TRAIN_OPTIONS, ...options };
    this.rng = new Rng(this.options.seed);
    const shape = brainShape(config);
    if (demos[0]!.input.length !== shape.sizes[0]) {
      throw new Error(`The examples have ${demos[0]!.input.length} inputs, the network expects ${shape.sizes[0]}`);
    }
    this.network = initial ?? createNetwork(shape, this.rng);
  }

  get done(): boolean {
    return this.history.length >= this.options.epochs;
  }

  /** Trains for `epochs` epochs (up to the planned total) and returns the latest report. */
  train(epochs = 1): EpochReport | null {
    for (let e = 0; e < epochs && !this.done; e += 1) {
      const order = this.rng.shuffle(Array.from({ length: this.demos.length }, (_, i) => i));
      let lossSum = 0;
      let correct = 0;
      for (let start = 0; start < order.length; start += this.options.batchSize) {
        const batch = order.slice(start, start + this.options.batchSize);
        const total = zeroGradients(this.network.shape);
        for (const index of batch) {
          const demo = this.demos[index]!;
          const target = new Float64Array(ACTIONS.length);
          target[demo.action] = 1;
          const result = forward(this.network, demo.input);
          lossSum += softmaxCrossEntropy.value(result.output, target);
          if (argmax(result.output) === demo.action) {
            correct += 1;
          }
          accumulateGradients(total, backward(this.network, result, target, softmaxCrossEntropy), 1 / batch.length);
        }
        applyGradients(this.network, total, this.options.learningRate);
      }
      this.history.push({ epoch: this.history.length + 1, loss: lossSum / this.demos.length, accuracy: correct / this.demos.length });
    }
    return this.history.at(-1) ?? null;
  }

  brain(): MlpBrain {
    return mlpBrainFromNetwork(this.network, this.config);
  }
}

/** Accuracy of a network on a set of examples (how often it chooses the teacher's action). */
export function accuracy(network: Network, demos: readonly Demo[]): number {
  let correct = 0;
  for (const demo of demos) {
    if (argmax(forward(network, demo.input).output) === demo.action) {
      correct += 1;
    }
  }
  return demos.length === 0 ? 0 : correct / demos.length;
}

export function toDemoFile(demos: Demo[], config: SimConfig): DemoFile {
  return { format: DEMOS_FORMAT, version: 1, scenario: config.scenario, memory: config.sensors.MEMORY, demos };
}

export function parseDemoFile(data: unknown, config: SimConfig): Demo[] {
  const file = data as Partial<DemoFile> | null;
  if (!file || file.format !== DEMOS_FORMAT || !Array.isArray(file.demos)) {
    throw new Error(`Not a recorded-matches file (${DEMOS_FORMAT})`);
  }
  if (file.scenario !== config.scenario || file.memory !== config.sensors.MEMORY) {
    throw new Error(`Matches recorded in scenario "${String(file.scenario)}" with memory "${String(file.memory)}"`);
  }
  const size = brainInputLabels(config).length;
  for (const demo of file.demos) {
    if (!Array.isArray(demo.input) || demo.input.length !== size || !Number.isInteger(demo.action) || demo.action < 0 || demo.action >= ACTIONS.length) {
      throw new Error('Invalid example in the file');
    }
  }
  return file.demos;
}
