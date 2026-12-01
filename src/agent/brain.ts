/**
 * Il cervello del nano: dalla percezione all'azione.
 *
 *   sensori (+ memoria) → rete → 5 valori, uno per azione → vince il più alto (argmax)
 *
 * `Brain` è l'interfaccia comune a tutti i tipi di cervello (la rete a strati
 * fissi di questo file e, in fase 5, le reti NEAT). Un cervello può avere uno
 * stato interno (la memoria), quindi ogni partita ne usa uno suo.
 */

import { ACTIONS, type Action, type MemoryMode, type SimConfig } from '../config.ts';
import { argmax } from '../nn/math.ts';
import { decode, forward, type ForwardResult, type Network, type NetworkShape } from '../nn/network.ts';
import { sensorLayout } from './sensors.ts';

/** Cosa serve al pannello "cervello visibile" per disegnare una decisione. */
export type BrainTrace =
  | { readonly kind: 'mlp'; readonly network: Network; readonly forward: ForwardResult }
  | {
      readonly kind: 'graph';
      /** Nodi in ordine di calcolo, con lo strato (profondità) per il disegno. */
      readonly nodes: ReadonlyArray<{ readonly id: number; readonly layer: number; readonly value: number; readonly kind: 'input' | 'bias' | 'hidden' | 'output' }>;
      readonly edges: ReadonlyArray<{ readonly from: number; readonly to: number; readonly weight: number }>;
    };

export interface Decision {
  readonly action: Action;
  readonly actionIndex: number;
  readonly outputs: Float64Array;
  /** Input completo della rete (sensori + memoria). */
  readonly input: Float64Array;
  readonly trace: BrainTrace;
}

export interface Brain {
  readonly kind: 'mlp' | 'neat';
  /** Etichette dell'input completo (sensori + memoria), nell'ordine della rete. */
  readonly inputLabels: readonly string[];
  think(sensors: Float64Array): Decision;
  /** Cancella la memoria (inizio di una nuova partita). */
  reset(): void;
}

// ---------------------------------------------------------------------------
// Memoria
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
      return ACTIONS.map((a) => `prima:${a}`);
    case 'hidden':
      return Array.from({ length: hidden }, (_, i) => `h${i + 1}(t-1)`);
    default:
      return [];
  }
}

/** Forma della rete a strati per una configurazione: [sensori + memoria, nascosto, 5 azioni]. */
export function brainShape(config: SimConfig): NetworkShape {
  const inputs = sensorLayout(config.sensors).size + memorySize(config.sensors.MEMORY, config.hidden);
  return { sizes: [inputs, config.hidden, ACTIONS.length], activations: ['tanh', 'linear'] };
}

export function brainInputLabels(config: SimConfig): string[] {
  return [...sensorLayout(config.sensors).labels, ...memoryLabels(config.sensors.MEMORY, config.hidden)];
}

// ---------------------------------------------------------------------------
// Rete a strati (MLP), con memoria opzionale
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
      throw new RangeError(`Il cervello ha ${network.shape.sizes[0]} input ma ${inputLabels.length} etichette`);
    }
  }

  think(sensors: Float64Array): Decision {
    const input = new Float64Array(sensors.length + this.state.length);
    input.set(sensors);
    input.set(this.state, sensors.length);
    const result = forward(this.network, input);
    const actionIndex = argmax(result.output);

    // la memoria per il prossimo tick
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

/** Cervello a strati da un genoma piatto, con la forma e la memoria della configurazione. */
export function mlpBrainFromGenome(genome: ArrayLike<number>, config: SimConfig): MlpBrain {
  return new MlpBrain(decode(genome, brainShape(config)), config.sensors.MEMORY, brainInputLabels(config));
}

export function mlpBrainFromNetwork(network: Network, config: SimConfig): MlpBrain {
  return new MlpBrain(network, config.sensors.MEMORY, brainInputLabels(config));
}
