/**
 * Imitation learning (fase 5): invece di evolvere un cervello per tentativi,
 * lo si addestra con la backpropagation a *imitare* qualcuno che gioca già:
 * una persona (partite registrate nella modalità Gioca) o un campione evoluto.
 *
 * È un problema di classificazione: dato l'input della rete (sensori +
 * memoria), qual è l'azione giusta tra le 5? Si usa la cross-entropy su
 * softmax e la discesa del gradiente a mini-batch.
 *
 *   - behavior cloning: si registrano le partite dell'insegnante e si impara da quelle
 *   - DAgger: si fa giocare l'allievo, si chiede all'insegnante cosa avrebbe fatto
 *     nelle situazioni in cui l'allievo è finito, e si aggiunge al dataset.
 *     Serve perché l'allievo sbaglia, finisce in situazioni che l'insegnante
 *     non ha mai visto, e lì non sa cosa fare (distribution shift)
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
  /** Input completo della rete (sensori + memoria). */
  readonly input: number[];
  /** Indice dell'azione scelta (in ACTIONS). */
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

/** L'imitazione funziona con memoria "none" o "action": lo stato nascosto di una rete che non esiste ancora non si può registrare. */
export function imitationSupported(config: SimConfig): boolean {
  return config.sensors.MEMORY !== 'hidden';
}

/** Input della rete dato ciò che il nano vede e la sua azione precedente (null al primo tick). */
export function demoInput(sensors: Float64Array, previousAction: number | null, memory: MemoryMode): Float64Array {
  const extra = memory === 'action' ? ACTIONS.length : 0;
  const input = new Float64Array(sensors.length + extra);
  input.set(sensors);
  if (memory === 'action' && previousAction !== null) {
    input[sensors.length + previousAction] = 1;
  }
  return input;
}

/** Behavior cloning: l'insegnante gioca da solo su ogni mappa, si registra ogni sua decisione. */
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
 * DAgger: gioca l'allievo; in ogni situazione che incontra si chiede
 * all'insegnante quale azione avrebbe scelto, *con la stessa memoria
 * dell'allievo* (l'azione davvero eseguita al tick prima).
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
  /** Frazione di esempi in cui l'azione più probabile è quella dell'insegnante. */
  readonly accuracy: number;
}

/**
 * Addestramento a mini-batch, un'epoca alla volta (così la UI può mostrare
 * i progressi senza bloccarsi). Ogni epoca mescola gli esempi, li divide in
 * batch e per ogni batch fa un passo di discesa del gradiente.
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
      throw new Error('L\'imitazione non supporta la memoria "hidden"');
    }
    if (demos.length === 0) {
      throw new Error('Nessun esempio da imitare');
    }
    this.config = config;
    this.demos = demos;
    this.options = { ...DEFAULT_TRAIN_OPTIONS, ...options };
    this.rng = new Rng(this.options.seed);
    const shape = brainShape(config);
    if (demos[0]!.input.length !== shape.sizes[0]) {
      throw new Error(`Gli esempi hanno ${demos[0]!.input.length} input, la rete ne vuole ${shape.sizes[0]}`);
    }
    this.network = initial ?? createNetwork(shape, this.rng);
  }

  get done(): boolean {
    return this.history.length >= this.options.epochs;
  }

  /** Allena per `epochs` epoche (fino al totale previsto) e restituisce l'ultimo resoconto. */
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

/** Accuratezza di una rete su un insieme di esempi (quanto spesso sceglie l'azione dell'insegnante). */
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
    throw new Error(`Non è un file di partite registrate (${DEMOS_FORMAT})`);
  }
  if (file.scenario !== config.scenario || file.memory !== config.sensors.MEMORY) {
    throw new Error(`Partite registrate nello scenario "${String(file.scenario)}" con memoria "${String(file.memory)}"`);
  }
  const size = brainInputLabels(config).length;
  for (const demo of file.demos) {
    if (!Array.isArray(demo.input) || demo.input.length !== size || !Number.isInteger(demo.action) || demo.action < 0 || demo.action >= ACTIONS.length) {
      throw new Error('Esempio non valido nel file');
    }
  }
  return file.demos;
}
