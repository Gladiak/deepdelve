/**
 * Rete neurale feed-forward completamente connessa.
 *
 * Una rete è una sequenza di strati. Lo strato l trasforma il vettore
 * a_{l-1} (le uscite dello strato precedente, o l'input per il primo) in:
 *
 *     z_l = W_l · a_{l-1} + b_l        (somma pesata: "pre-attivazione")
 *     a_l = f_l(z_l)                    (attivazione, elemento per elemento)
 *
 * Il cervello del nano è [35 → 12 (tanh) → 5 (linear)], ma qui la rete è
 * generica: qualsiasi numero di strati e di neuroni (serve anche per XOR).
 */

import type { Rng } from '../rng.ts';
import { getActivation, type ActivationName } from './activations.ts';
import { cloneMatrix, matrix, matVec, vector, vectorFrom, type Matrix, type Vector } from './math.ts';

/** Descrizione serializzabile della forma di una rete. */
export interface NetworkShape {
  /** Neuroni per strato, input compreso. Es. [35, 12, 5]. */
  readonly sizes: readonly number[];
  /** Attivazione di ogni strato dopo l'input: lunghezza = sizes.length - 1. */
  readonly activations: readonly ActivationName[];
}

export interface Layer {
  /** Forma (neuroni in uscita × neuroni in ingresso). */
  readonly weights: Matrix;
  readonly biases: Vector;
  readonly activation: ActivationName;
}

export interface Network {
  readonly shape: NetworkShape;
  readonly layers: readonly Layer[];
}

/** Tutto ciò che il forward calcola: serve al backward e alla visualizzazione del "cervello". */
export interface ForwardResult {
  /**
   * Uscite di ogni strato, input compreso: activations[0] = input,
   * activations[l] = a_l. L'ultima è l'output della rete.
   */
  readonly activations: readonly Vector[];
  /** Pre-attivazioni z_l di ogni strato dopo l'input (preActivations[l-1] = z_l). */
  readonly preActivations: readonly Vector[];
  readonly output: Vector;
}

// ---------------------------------------------------------------------------
// Creazione
// ---------------------------------------------------------------------------

/**
 * Crea una rete con pesi inizializzati con Xavier/Glorot uniforme:
 *
 *     W ~ U(-limit, limit),   limit = sqrt(6 / (n_in + n_out))
 *
 * L'idea: se i pesi sono troppo grandi le tanh saturano (gradiente ~0),
 * se sono troppo piccoli il segnale si spegne strato dopo strato. Questa
 * scala mantiene circa costante la varianza del segnale attraverso la rete.
 * I bias partono da 0.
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

/** Propaga l'input attraverso la rete e restituisce anche tutti i valori intermedi. */
export function forward(net: Network, input: ArrayLike<number>): ForwardResult {
  const inputSize = net.shape.sizes[0] as number;
  if (input.length !== inputSize) {
    throw new RangeError(`forward: input di lunghezza ${input.length}, attesa ${inputSize}`);
  }

  let a = vectorFrom(input);
  const activations: Vector[] = [a];
  const preActivations: Vector[] = [];

  for (const layer of net.layers) {
    const f = getActivation(layer.activation);
    const z = matVec(layer.weights, a); // W · a
    for (let i = 0; i < z.length; i += 1) {
      z[i] = (z[i] as number) + (layer.biases[i] as number); // + b
    }
    a = z.map((zi) => f.apply(zi)); // f(z)
    preActivations.push(z);
    activations.push(a);
  }

  return { activations, preActivations, output: a };
}

// ---------------------------------------------------------------------------
// Genoma: la rete "srotolata" in un solo vettore di numeri
// ---------------------------------------------------------------------------

/**
 * Numero totale di parametri:  Σ_l (n_in · n_out + n_out).
 * Per il nano: (35·12 + 12) + (12·5 + 5) = 497.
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
 * Rete → genoma. Ordine: per ogni strato prima W (per righe) poi b.
 * Per una rete a 2 strati: W1, b1, W2, b2.
 *
 * L'evoluzione non sa nulla di strati e neuroni: muta e incrocia questo
 * vettore piatto, e `decode` lo trasforma di nuovo in una rete.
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

/** Genoma → rete (copia i valori: modificare la rete non tocca il genoma). */
export function decode(genome: ArrayLike<number>, shape: NetworkShape): Network {
  validateShape(shape);
  const expected = parameterCount(shape);
  if (genome.length !== expected) {
    throw new RangeError(`decode: genoma di ${genome.length} parametri, attesi ${expected}`);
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
    throw new RangeError('Una rete ha almeno uno strato di input e uno di output');
  }
  if (shape.activations.length !== shape.sizes.length - 1) {
    throw new RangeError(
      `Servono ${shape.sizes.length - 1} attivazioni (una per strato dopo l'input), ricevute ${shape.activations.length}`,
    );
  }
  for (const size of shape.sizes) {
    if (!Number.isInteger(size) || size < 1) {
      throw new RangeError(`Dimensione di strato non valida: ${size}`);
    }
  }
}

function copyShape(shape: NetworkShape): NetworkShape {
  return { sizes: [...shape.sizes], activations: [...shape.activations] };
}
