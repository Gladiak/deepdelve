/**
 * Addestramento con discesa del gradiente (backpropagation).
 *
 * Nel progetto i nani imparano per neuroevoluzione, che non usa gradienti.
 * Questo file serve a capire le basi (fase 0: XOR) e servirà per
 * l'imitation learning della fase 5.
 *
 * L'idea in tre passi:
 *   1. forward: calcolo l'output e quanto sbaglia (la loss L)
 *   2. backward: con la regola della catena calcolo ∂L/∂w per ogni peso w
 *   3. aggiornamento: sposto ogni peso un poco nella direzione che riduce L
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
  /** ∂L/∂output, un valore per ogni neurone di uscita */
  gradient(output: Vector, target: ArrayLike<number>): Vector;
}

/**
 * Errore quadratico medio:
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
 * softmax: trasforma valori qualsiasi in probabilità (positive, con somma 1).
 *     p_i = e^{o_i} / Σ_j e^{o_j}
 * Si sottrae il massimo prima dell'esponenziale: il risultato non cambia, ma
 * si evita che e^{o} esploda (stabilità numerica).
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
 * Cross-entropy su softmax, per la classificazione ("quale azione?").
 * Il target è il one-hot della classe giusta (o una distribuzione).
 *
 *     p = softmax(o),   L = -Σ_i t_i · log p_i
 *     ∂L/∂o_i = p_i - t_i
 *
 * La derivata è sorprendentemente semplice: "quanto ho dato a ogni classe
 * meno quanto avrei dovuto dare". Va usata con l'ultimo strato *lineare*:
 * la softmax sta dentro la loss.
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
// Gradienti
// ---------------------------------------------------------------------------

/** Gradienti di uno strato: stessa forma dei suoi pesi e dei suoi bias. */
export interface LayerGradients {
  readonly weights: Matrix;
  readonly biases: Vector;
}

export type Gradients = LayerGradients[];

/** Gradienti tutti a zero, con la forma della rete (per accumulare su un batch). */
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
 * Backpropagation per un singolo esempio.
 *
 * Partendo dall'uscita, per ogni strato l (dall'ultimo al primo):
 *
 *     δ_l   = ∂L/∂a_l ⊙ f_l'(z_l)        errore "dentro" i neuroni dello strato
 *     ∂L/∂W_l = δ_l ⊗ a_{l-1}           (prodotto esterno)
 *     ∂L/∂b_l = δ_l
 *     ∂L/∂a_{l-1} = W_lᵀ · δ_l           errore passato allo strato precedente
 *
 * È solo la regola della catena applicata strato per strato: ogni strato
 * riceve "quanto la loss cambia se cambio la mia uscita" e lo trasforma in
 * "quanto cambia se cambio i miei pesi" e "se cambia il mio ingresso".
 */
export function backward(
  net: Network,
  result: ForwardResult,
  target: ArrayLike<number>,
  loss: Loss = mse,
): Gradients {
  const grads = zeroGradients(net.shape);
  let dA = loss.gradient(result.output, target); // ∂L/∂a dell'ultimo strato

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

/** acc += g · k (per sommare i gradienti di più esempi). */
export function accumulateGradients(acc: Gradients, g: Gradients, k = 1): void {
  for (let l = 0; l < acc.length; l += 1) {
    addScaledInPlace(acc[l]!.weights.data, g[l]!.weights.data, k);
    addScaledInPlace(acc[l]!.biases, g[l]!.biases, k);
  }
}

/** Un passo di discesa del gradiente:  w ← w - η · ∂L/∂w  per ogni peso e bias. */
export function applyGradients(net: Network, grads: Gradients, learningRate: number): void {
  for (let l = 0; l < net.layers.length; l += 1) {
    addScaledInPlace(net.layers[l]!.weights.data, grads[l]!.weights.data, -learningRate);
    addScaledInPlace(net.layers[l]!.biases, grads[l]!.biases, -learningRate);
  }
}

/** Gradienti in un vettore piatto, nello stesso ordine di `encode` (W1, b1, W2, b2, ...). */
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
// Addestramento
// ---------------------------------------------------------------------------

export interface Sample {
  readonly input: ArrayLike<number>;
  readonly target: ArrayLike<number>;
}

/** Loss di un singolo esempio (solo forward, nessun aggiornamento). */
export function sampleLoss(net: Network, sample: Sample, loss: Loss = mse): number {
  return loss.value(forward(net, sample.input).output, sample.target);
}

/** Loss media su un insieme di esempi. */
export function datasetLoss(net: Network, samples: readonly Sample[], loss: Loss = mse): number {
  let sum = 0;
  for (const sample of samples) {
    sum += sampleLoss(net, sample, loss);
  }
  return sum / samples.length;
}

/**
 * Un passo di addestramento su un batch: media dei gradienti degli esempi,
 * poi un solo aggiornamento dei pesi. Restituisce la loss media del batch
 * calcolata *prima* dell'aggiornamento.
 */
export function trainBatch(
  net: Network,
  batch: readonly Sample[],
  learningRate: number,
  loss: Loss = mse,
): number {
  if (batch.length === 0) {
    throw new RangeError('trainBatch: batch vuoto');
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
    throw new RangeError(`Output di lunghezza ${output.length}, target di lunghezza ${target.length}`);
  }
}
