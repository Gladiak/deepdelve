/**
 * Training with gradient descent (backpropagation).
 *
 * In this project the dwarves learn through neuroevolution, which does not use gradients.
 * This file is here to understand the basics (phase 0: XOR) and will be used for
 * the imitation learning of phase 5.
 *
 * The idea in three steps:
 *   1. forward: compute the output and how wrong it is (the loss L)
 *   2. backward: with the chain rule, compute ∂L/∂w for every weight w
 *   3. update: move every weight a little in the direction that reduces L
 *        w ← w - η · ∂L/∂w     (η = learning rate)
 */

import { getActivation } from './activations.ts';
import { addOuterInPlace, addScaledInPlace, matrix, matTVec, vector, type Matrix, type Vector } from './math.ts';
import { forward, parameterCount, type ForwardResult, type Network, type NetworkShape } from './network.ts';

// ---------------------------------------------------------------------------
// Loss
// ---------------------------------------------------------------------------

export interface Loss {
  readonly name: string;
  /** L(output, target) */
  value(output: Vector, target: ArrayLike<number>): number;
  /** ∂L/∂output, one value for each output neuron */
  gradient(output: Vector, target: ArrayLike<number>): Vector;
}

/**
 * Mean squared error:
 *     L = (1/n) · Σ_i (o_i - t_i)²
 *     ∂L/∂o_i = (2/n) · (o_i - t_i)
 */
export const mse: Loss = {
  name: 'mse',
  value(output, target) {
    assertSameLength(output, target);
    let sum = 0;
    for (let i = 0; i < output.length; i += 1) {
      const diff = (output[i] as number) - (target[i] as number);
      sum += diff * diff;
    }
    return sum / output.length;
  },
  gradient(output, target) {
    assertSameLength(output, target);
    const grad = vector(output.length);
    for (let i = 0; i < output.length; i += 1) {
      grad[i] = (2 / output.length) * ((output[i] as number) - (target[i] as number));
    }
    return grad;
  },
};

/**
 * softmax: turns arbitrary values into probabilities (positive, summing to 1).
 *     p_i = e^{o_i} / Σ_j e^{o_j}
 * The maximum is subtracted before the exponential: the result does not change, but
 * it prevents e^{o} from blowing up (numerical stability).
 */
export function softmax(values: ArrayLike<number>): Vector {
  let max = -Infinity;
  for (let i = 0; i < values.length; i += 1) {
    max = Math.max(max, values[i] as number);
  }
  const out = vector(values.length);
  let sum = 0;
  for (let i = 0; i < values.length; i += 1) {
    out[i] = Math.exp((values[i] as number) - max);
    sum += out[i] as number;
  }
  for (let i = 0; i < out.length; i += 1) {
    out[i] = (out[i] as number) / sum;
  }
  return out;
}

/**
 * Cross-entropy over softmax, for classification ("which action?").
 * The target is the one-hot vector of the correct class (or a distribution).
 *
 *     p = softmax(o),   L = -Σ_i t_i · log p_i
 *     ∂L/∂o_i = p_i - t_i
 *
 * The derivative is surprisingly simple: "how much I gave to each class
 * minus how much I should have given". It must be used with a *linear* last layer:
 * the softmax lives inside the loss.
 */
export const softmaxCrossEntropy: Loss = {
  name: 'softmax-cross-entropy',
  value(output, target) {
    assertSameLength(output, target);
    const p = softmax(output);
    let loss = 0;
    for (let i = 0; i < p.length; i += 1) {
      const t = target[i] as number;
      if (t > 0) {
        loss -= t * Math.log(Math.max(1e-12, p[i] as number));
      }
    }
    return loss;
  },
  gradient(output, target) {
    assertSameLength(output, target);
    const p = softmax(output);
    for (let i = 0; i < p.length; i += 1) {
      p[i] = (p[i] as number) - (target[i] as number);
    }
    return p;
  },
};

// ---------------------------------------------------------------------------
// Gradients
// ---------------------------------------------------------------------------

/** Gradients of a layer: same shape as its weights and its biases. */
export interface LayerGradients {
  readonly weights: Matrix;
  readonly biases: Vector;
}

export type Gradients = LayerGradients[];

/** All-zero gradients, with the network's shape (for accumulating over a batch). */
export function zeroGradients(shape: NetworkShape): Gradients {
  const grads: Gradients = [];
  for (let l = 1; l < shape.sizes.length; l += 1) {
    const nIn = shape.sizes[l - 1] as number;
    const nOut = shape.sizes[l] as number;
    grads.push({ weights: matrix(nOut, nIn), biases: vector(nOut) });
  }
  return grads;
}

/**
 * Backpropagation for a single example.
 *
 * Starting from the output, for each layer l (from the last to the first):
 *
 *     δ_l   = ∂L/∂a_l ⊙ f_l'(z_l)        error "inside" the layer's neurons
 *     ∂L/∂W_l = δ_l ⊗ a_{l-1}           (outer product)
 *     ∂L/∂b_l = δ_l
 *     ∂L/∂a_{l-1} = W_lᵀ · δ_l           error passed on to the previous layer
 *
 * It is just the chain rule applied layer by layer: each layer
 * receives "how much the loss changes if I change my output" and turns it into
 * "how much it changes if I change my weights" and "if my input changes".
 */
export function backward(
  net: Network,
  result: ForwardResult,
  target: ArrayLike<number>,
  loss: Loss = mse,
): Gradients {
  const grads = zeroGradients(net.shape);
  let dA = loss.gradient(result.output, target); // ∂L/∂a of the last layer

  for (let l = net.layers.length - 1; l >= 0; l -= 1) {
    const layer = net.layers[l]!;
    const layerGrads = grads[l]!;
    const f = getActivation(layer.activation);
    const z = result.preActivations[l]!;
    const a = result.activations[l + 1]!;
    const aPrev = result.activations[l]!;

    // δ = ∂L/∂a ⊙ f'(z)
    const delta = vector(z.length);
    for (let i = 0; i < z.length; i += 1) {
      delta[i] = (dA[i] as number) * f.derivative(z[i] as number, a[i] as number);
    }

    addOuterInPlace(layerGrads.weights, delta, aPrev); // ∂L/∂W = δ ⊗ a_prev
    layerGrads.biases.set(delta); //                       ∂L/∂b = δ

    if (l > 0) {
      dA = matTVec(layer.weights, delta); //               ∂L/∂a_prev = Wᵀ · δ
    }
  }
  return grads;
}

/** acc += g · k (to sum the gradients of several examples). */
export function accumulateGradients(acc: Gradients, g: Gradients, k = 1): void {
  for (let l = 0; l < acc.length; l += 1) {
    addScaledInPlace(acc[l]!.weights.data, g[l]!.weights.data, k);
    addScaledInPlace(acc[l]!.biases, g[l]!.biases, k);
  }
}

/** One gradient descent step:  w ← w - η · ∂L/∂w  for every weight and bias. */
export function applyGradients(net: Network, grads: Gradients, learningRate: number): void {
  for (let l = 0; l < net.layers.length; l += 1) {
    addScaledInPlace(net.layers[l]!.weights.data, grads[l]!.weights.data, -learningRate);
    addScaledInPlace(net.layers[l]!.biases, grads[l]!.biases, -learningRate);
  }
}

/** Gradients in a flat vector, in the same order as `encode` (W1, b1, W2, b2, ...). */
export function flattenGradients(grads: Gradients, shape: NetworkShape): Float64Array {
  const flat = new Float64Array(parameterCount(shape));
  let offset = 0;
  for (const g of grads) {
    flat.set(g.weights.data, offset);
    offset += g.weights.data.length;
    flat.set(g.biases, offset);
    offset += g.biases.length;
  }
  return flat;
}

// ---------------------------------------------------------------------------
// Training
// ---------------------------------------------------------------------------

export interface Sample {
  readonly input: ArrayLike<number>;
  readonly target: ArrayLike<number>;
}

/** Loss of a single example (forward only, no update). */
export function sampleLoss(net: Network, sample: Sample, loss: Loss = mse): number {
  return loss.value(forward(net, sample.input).output, sample.target);
}

/** Mean loss over a set of examples. */
export function datasetLoss(net: Network, samples: readonly Sample[], loss: Loss = mse): number {
  let sum = 0;
  for (const sample of samples) {
    sum += sampleLoss(net, sample, loss);
  }
  return sum / samples.length;
}

/**
 * One training step on a batch: average of the examples' gradients,
 * then a single weight update. Returns the batch's mean loss
 * computed *before* the update.
 */
export function trainBatch(
  net: Network,
  batch: readonly Sample[],
  learningRate: number,
  loss: Loss = mse,
): number {
  if (batch.length === 0) {
    throw new RangeError('trainBatch: empty batch');
  }
  const total = zeroGradients(net.shape);
  let lossSum = 0;
  for (const sample of batch) {
    const result = forward(net, sample.input);
    lossSum += loss.value(result.output, sample.target);
    accumulateGradients(total, backward(net, result, sample.target, loss), 1 / batch.length);
  }
  applyGradients(net, total, learningRate);
  return lossSum / batch.length;
}

// ---------------------------------------------------------------------------

function assertSameLength(output: Vector, target: ArrayLike<number>): void {
  if (output.length !== target.length) {
    throw new RangeError(`Output of length ${output.length}, target of length ${target.length}`);
  }
}
