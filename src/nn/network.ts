/**
 * Fully connected feed-forward neural network.
 *
 * A network is a sequence of layers. Layer l transforms the vector
 * a_{l-1} (the outputs of the previous layer, or the input for the first one) into:
 *
 *     z_l = W_l · a_{l-1} + b_l        (weighted sum: "pre-activation")
 *     a_l = f_l(z_l)                    (activation, element-wise)
 *
 * The dwarf's brain is [35 → 12 (tanh) → 5 (linear)], but here the network is
 * generic: any number of layers and neurons (it is also used for XOR).
 */

import type { Rng } from '../rng.ts';
import { getActivation, type ActivationName } from './activations.ts';
import { cloneMatrix, matrix, matVec, vector, vectorFrom, type Matrix, type Vector } from './math.ts';

/** Serializable description of a network's shape. */
export interface NetworkShape {
  /** Neurons per layer, input included. E.g. [35, 12, 5]. */
  readonly sizes: readonly number[];
  /** Activation of each layer after the input: length = sizes.length - 1. */
  readonly activations: readonly ActivationName[];
}

export interface Layer {
  /** Shape (output neurons × input neurons). */
  readonly weights: Matrix;
  readonly biases: Vector;
  readonly activation: ActivationName;
}

export interface Network {
  readonly shape: NetworkShape;
  readonly layers: readonly Layer[];
}

/** Everything the forward pass computes: needed by the backward pass and by the "brain" visualization. */
export interface ForwardResult {
  /**
   * Outputs of every layer, input included: activations[0] = input,
   * activations[l] = a_l. The last one is the network's output.
   */
  readonly activations: readonly Vector[];
  /** Pre-activations z_l of every layer after the input (preActivations[l-1] = z_l). */
  readonly preActivations: readonly Vector[];
  readonly output: Vector;
}

// ---------------------------------------------------------------------------
// Creation
// ---------------------------------------------------------------------------

/**
 * Creates a network with weights initialized with uniform Xavier/Glorot:
 *
 *     W ~ U(-limit, limit),   limit = sqrt(6 / (n_in + n_out))
 *
 * The idea: if the weights are too large the tanh units saturate (gradient ~0),
 * if they are too small the signal fades away layer after layer. This
 * scale keeps the variance of the signal roughly constant across the network.
 * Biases start at 0.
 */
export function createNetwork(shape: NetworkShape, rng: Rng): Network {
  validateShape(shape);
  const layers: Layer[] = [];
  for (let l = 1; l < shape.sizes.length; l += 1) {
    const nIn = shape.sizes[l - 1] as number;
    const nOut = shape.sizes[l] as number;
    const limit = Math.sqrt(6 / (nIn + nOut));
    const weights = matrix(nOut, nIn);
    for (let i = 0; i < weights.data.length; i += 1) {
      weights.data[i] = rng.range(-limit, limit);
    }
    layers.push({
      weights,
      biases: vector(nOut),
      activation: shape.activations[l - 1] as ActivationName,
    });
  }
  return { shape: copyShape(shape), layers };
}

export function cloneNetwork(net: Network): Network {
  return {
    shape: copyShape(net.shape),
    layers: net.layers.map((layer) => ({
      weights: cloneMatrix(layer.weights),
      biases: layer.biases.slice(),
      activation: layer.activation,
    })),
  };
}

// ---------------------------------------------------------------------------
// Forward
// ---------------------------------------------------------------------------

/** Propagates the input through the network and also returns all the intermediate values. */
export function forward(net: Network, input: ArrayLike<number>): ForwardResult {
  const inputSize = net.shape.sizes[0] as number;
  if (input.length !== inputSize) {
    throw new RangeError(`forward: input of length ${input.length}, expected ${inputSize}`);
  }

  let a = vectorFrom(input);
  const activations: Vector[] = [a];
  const preActivations: Vector[] = [];

  for (const layer of net.layers) {
    const apply = getActivation(layer.activation).apply;
    const z = matVec(layer.weights, a); // W · a
    a = new Float64Array(z.length);
    for (let i = 0; i < z.length; i += 1) {
      z[i] = (z[i] as number) + (layer.biases[i] as number); // + b
      a[i] = apply(z[i] as number); // f(z)
    }
    preActivations.push(z);
    activations.push(a);
  }

  return { activations, preActivations, output: a };
}

// ---------------------------------------------------------------------------
// Genome: the network "unrolled" into a single vector of numbers
// ---------------------------------------------------------------------------

/**
 * Total number of parameters:  Σ_l (n_in · n_out + n_out).
 * For the dwarf: (35·12 + 12) + (12·5 + 5) = 497.
 */
export function parameterCount(shape: NetworkShape): number {
  let count = 0;
  for (let l = 1; l < shape.sizes.length; l += 1) {
    const nIn = shape.sizes[l - 1] as number;
    const nOut = shape.sizes[l] as number;
    count += nIn * nOut + nOut;
  }
  return count;
}

/**
 * Network → genome. Order: for each layer first W (row by row), then b.
 * For a 2-layer network: W1, b1, W2, b2.
 *
 * Evolution knows nothing about layers and neurons: it mutates and crosses over this
 * flat vector, and `decode` turns it back into a network.
 */
export function encode(net: Network): Float64Array {
  const genome = new Float64Array(parameterCount(net.shape));
  let offset = 0;
  for (const layer of net.layers) {
    genome.set(layer.weights.data, offset);
    offset += layer.weights.data.length;
    genome.set(layer.biases, offset);
    offset += layer.biases.length;
  }
  return genome;
}

/** Genome → network (copies the values: modifying the network does not touch the genome). */
export function decode(genome: ArrayLike<number>, shape: NetworkShape): Network {
  validateShape(shape);
  const expected = parameterCount(shape);
  if (genome.length !== expected) {
    throw new RangeError(`decode: genome of ${genome.length} parameters, expected ${expected}`);
  }
  const values = Float64Array.from(genome);
  const layers: Layer[] = [];
  let offset = 0;
  for (let l = 1; l < shape.sizes.length; l += 1) {
    const nIn = shape.sizes[l - 1] as number;
    const nOut = shape.sizes[l] as number;
    const weights: Matrix = { rows: nOut, cols: nIn, data: values.slice(offset, offset + nIn * nOut) };
    offset += nIn * nOut;
    const biases = values.slice(offset, offset + nOut);
    offset += nOut;
    layers.push({ weights, biases, activation: shape.activations[l - 1] as ActivationName });
  }
  return { shape: copyShape(shape), layers };
}

// ---------------------------------------------------------------------------

function validateShape(shape: NetworkShape): void {
  if (shape.sizes.length < 2) {
    throw new RangeError('A network has at least one input layer and one output layer');
  }
  if (shape.activations.length !== shape.sizes.length - 1) {
    throw new RangeError(
      `${shape.sizes.length - 1} activations are required (one per layer after the input), got ${shape.activations.length}`,
    );
  }
  for (const size of shape.sizes) {
    if (!Number.isInteger(size) || size < 1) {
      throw new RangeError(`Invalid layer size: ${size}`);
    }
  }
}

function copyShape(shape: NetworkShape): NetworkShape {
  return { sizes: [...shape.sizes], activations: [...shape.activations] };
}
