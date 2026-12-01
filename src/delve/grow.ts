/**
 * Growing the brain without making it forget anything (DESIGN.md §11.8).
 *
 * The genome is the "unrolled" network (for each layer W by rows, then b: see
 * `nn/network.ts`). Growing means moving to a bigger shape and copying the old
 * weights back into place:
 *
 *   - **more hidden neurons:** the *incoming* weights of the new neurons
 *     start small and random (so mutations have something to work with), the
 *     *outgoing* ones at zero. A neuron with zero outputs changes nothing: the
 *     network answers exactly as before.
 *   - **one more layer:** the new tanh layer (as wide as the last hidden one)
 *     starts as a shrunken identity, W = s·I, and the output layer is
 *     multiplied by 1/s. Since tanh(s·a)/s ≈ a for small s, the network
 *     answers almost as before (not exactly: tanh is not linear); then
 *     evolution learns to use the extra depth.
 */

import { ACTIONS } from '../config.ts';
import type { ActivationName } from '../nn/activations.ts';
import { decode, encode, parameterCount, type NetworkShape } from '../nn/network.ts';
import { matrix, vector, type Matrix } from '../nn/math.ts';
import type { Rng } from '../rng.ts';
import { DELVE_INPUTS, DELVE_LABELS } from './senses.ts';

/** The shape of the dwarves' brain: 96 fixed inputs, the hidden layers, 5 actions. */
export function delveShape(hidden: readonly number[]): NetworkShape {
  return {
    sizes: [DELVE_INPUTS, ...hidden, ACTIONS.length],
    activations: [...hidden.map((): ActivationName => 'tanh'), 'linear'],
  };
}

export function hiddenOf(shape: NetworkShape): number[] {
  return shape.sizes.slice(1, -1) as number[];
}

/** Adds `count` neurons to the last hidden layer. */
export function addHiddenNeurons(genome: Float64Array, shape: NetworkShape, count: number, rng: Rng): { genome: Float64Array; shape: NetworkShape } {
  const net = decode(genome, shape);
  const hidden = hiddenOf(shape);
  const target = hidden.length - 1; // index of the hidden layer that grows
  const newHidden = hidden.map((h, i) => (i === target ? h + count : h));
  const newShape = delveShape(newHidden);
  const layers = net.layers.map((layer, l) => {
    let weights = layer.weights;
    let biases = layer.biases;
    if (l === target) {
      // more rows: the incoming weights of the new neurons, small and random
      const limit = 0.5 * Math.sqrt(6 / (weights.cols + weights.rows + count));
      weights = resize(weights, weights.rows + count, weights.cols, () => rng.range(-limit, limit));
      const b = vector(biases.length + count);
      b.set(biases);
      biases = b;
    } else if (l === target + 1) {
      // more columns: the outputs of the new neurons, at zero
      weights = resize(weights, weights.rows, weights.cols + count, () => 0);
    }
    return { ...layer, weights, biases };
  });
  return { genome: encode({ shape: newShape, layers }), shape: newShape };
}

/** Scale of the new layer: tanh(s·a)/s ≈ a. */
export const LAYER_SCALE = 0.2;

/** Adds a hidden (tanh) layer after the last one, as wide as it. */
export function addHiddenLayer(genome: Float64Array, shape: NetworkShape): { genome: Float64Array; shape: NetworkShape } {
  const net = decode(genome, shape);
  const hidden = hiddenOf(shape);
  const width = hidden.at(-1)!;
  const newShape = delveShape([...hidden, width]);
  const identity = matrix(width, width);
  for (let i = 0; i < width; i += 1) identity.data[i * width + i] = LAYER_SCALE;
  const output = net.layers.at(-1)!;
  const scaledOutput = { ...output, weights: { ...output.weights, data: output.weights.data.map((w) => w / LAYER_SCALE) } };
  const layers = [
    ...net.layers.slice(0, -1),
    { weights: identity, biases: vector(width), activation: 'tanh' as ActivationName },
    scaledOutput,
  ];
  return { genome: encode({ shape: newShape, layers }), shape: newShape };
}

/** A bigger matrix with the old values in the top left and `fill` in the new cells. */
function resize(m: Matrix, rows: number, cols: number, fill: () => number): Matrix {
  const out = matrix(rows, cols);
  for (let r = 0; r < rows; r += 1) {
    for (let c = 0; c < cols; c += 1) {
      out.data[r * cols + c] = r < m.rows && c < m.cols ? m.data[r * m.cols + c]! : fill();
    }
  }
  return out;
}

/**
 * The input layout before the "visited N/E/S/W" senses were added (92
 * inputs): the same list without them. Saves without an `inputs` list use it.
 */
export const LEGACY_INPUT_LABELS: readonly string[] = DELVE_LABELS.filter((label) => !label.startsWith('visited '));

/**
 * Brings a genome saved with an older input layout to today's layout. Each
 * input keeps its weights if it still exists (matched by label); new inputs
 * start with weight 0, so the network answers exactly as before until
 * evolution starts using them. Everything after the first layer's weights is
 * unchanged.
 */
export function migrateInputs(genome: ArrayLike<number>, hidden: readonly number[], oldLabels: readonly string[]): Float64Array {
  const first = hidden[0]!;
  const oldInputs = oldLabels.length;
  const shape = delveShape(hidden);
  const out = new Float64Array(parameterCount(shape));
  // first layer: W1 (first × inputs, row by row), then everything else as is
  for (let row = 0; row < first; row += 1) {
    DELVE_LABELS.forEach((label, col) => {
      const old = oldLabels.indexOf(label);
      out[row * DELVE_INPUTS + col] = old >= 0 ? genome[row * oldInputs + old]! : 0;
    });
  }
  const oldRest = first * oldInputs;
  const newRest = first * DELVE_INPUTS;
  for (let i = 0; oldRest + i < genome.length; i += 1) out[newRest + i] = genome[oldRest + i]!;
  return out;
}

/** How many inputs a genome of this length has, for the given hidden layers. */
export function inputsOf(length: number, hidden: readonly number[]): number {
  const rest = parameterCount(delveShape(hidden)) - hidden[0]! * DELVE_INPUTS;
  return (length - rest) / hidden[0]!;
}

/** The scale a layer's weights and biases live on, for mutation. */
export interface LayerScale {
  readonly w: number;
  readonly b: number;
}

export function unitScales(shape: NetworkShape): LayerScale[] {
  return shape.activations.map(() => ({ w: 1, b: 1 }));
}

/**
 * The scales after adding a layer. All 1 for a fresh network; the new layer
 * lives on LAYER_SCALE (its weights start at 0.2·I, and a bias change counts
 * against that same 0.2), the output layer's weights on 1/LAYER_SCALE (they
 * were multiplied by 5) while its biases were not touched. Mutating each gene
 * by sigma × its scale keeps mutations the same size *relative to the
 * weights*: without it a mutation of 0.2 on a weight of 0.2 is a 100% change,
 * and the dwarves born after buying the second layer broke (arrivals 30% →
 * 12%, see DESIGN.md §11.14).
 */
export function layerScalesAfterNewLayer(scales: readonly LayerScale[]): LayerScale[] {
  const output = scales.at(-1)!;
  return [...scales.slice(0, -1), { w: LAYER_SCALE, b: LAYER_SCALE }, { w: output.w / LAYER_SCALE, b: output.b }];
}

/** One multiplier per gene (weights then biases of each layer), from the layer scales. */
export function geneScales(shape: NetworkShape, scales: readonly LayerScale[]): Float64Array {
  const out = new Float64Array(parameterCount(shape));
  let offset = 0;
  for (let l = 1; l < shape.sizes.length; l += 1) {
    const weights = shape.sizes[l - 1]! * shape.sizes[l]!;
    const biases = shape.sizes[l]!;
    const scale = scales[l - 1] ?? { w: 1, b: 1 };
    out.fill(scale.w, offset, offset + weights);
    out.fill(scale.b, offset + weights, offset + weights + biases);
    offset += weights + biases;
  }
  return out;
}
