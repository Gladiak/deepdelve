import { describe, expect, it } from 'vitest';
import { BRAIN_SHAPE } from '../src/config.ts';
import type { ActivationName } from '../src/nn/activations.ts';
import { argmax, matTVec, matVec, vectorFrom, type Matrix } from '../src/nn/math.ts';
import { createNetwork, decode, encode, forward, parameterCount, type NetworkShape } from '../src/nn/network.ts';
import { backward, datasetLoss, flattenGradients, mse, sampleLoss, softmax, softmaxCrossEntropy, trainBatch, type Loss, type Sample } from '../src/nn/train.ts';
import { Rng } from '../src/rng.ts';

describe('math', () => {
  // M = [[1, 2, 3],
  //      [4, 5, 6]]
  const m: Matrix = { rows: 2, cols: 3, data: vectorFrom([1, 2, 3, 4, 5, 6]) };

  it('matVec calcola M · x', () => {
    expect([...matVec(m, vectorFrom([1, 0, -1]))]).toEqual([-2, -2]);
  });

  it('matTVec calcola Mᵀ · x', () => {
    expect([...matTVec(m, vectorFrom([1, 1]))]).toEqual([5, 7, 9]);
  });

  it('argmax restituisce il primo massimo', () => {
    expect(argmax([0.1, 0.9, 0.9, -1])).toBe(1);
  });
});

describe('network', () => {
  it('il cervello del nano ha 497 parametri', () => {
    expect(BRAIN_SHAPE.sizes).toEqual([35, 12, 5]);
    expect(parameterCount(BRAIN_SHAPE)).toBe(497);
  });

  it('Xavier: pesi entro ±sqrt(6/(in+out)) e bias a zero', () => {
    const net = createNetwork(BRAIN_SHAPE, new Rng(1));
    const limit1 = Math.sqrt(6 / (35 + 12));
    for (const w of net.layers[0]!.weights.data) {
      expect(Math.abs(w)).toBeLessThanOrEqual(limit1);
    }
    expect([...net.layers[0]!.biases].every((b) => b === 0)).toBe(true);
  });

  it('stesso seed → stessa rete', () => {
    expect(encode(createNetwork(BRAIN_SHAPE, new Rng(8)))).toEqual(encode(createNetwork(BRAIN_SHAPE, new Rng(8))));
  });

  it('forward restituisce le attivazioni di ogni strato', () => {
    const net = createNetwork(BRAIN_SHAPE, new Rng(2));
    const result = forward(net, new Array(35).fill(0.5));
    expect(result.activations.map((a) => a.length)).toEqual([35, 12, 5]);
    expect(result.preActivations.map((z) => z.length)).toEqual([12, 5]);
    expect(result.output).toBe(result.activations[2]);
    // strato nascosto tanh: valori in (-1, 1)
    for (const a of result.activations[1]!) {
      expect(Math.abs(a)).toBeLessThan(1);
    }
  });

  it('encode → decode restituisce una rete identica', () => {
    const net = createNetwork(BRAIN_SHAPE, new Rng(3));
    const genome = encode(net);
    expect(genome).toHaveLength(497);
    const copy = decode(genome, BRAIN_SHAPE);
    expect(encode(copy)).toEqual(genome);
    const input = Array.from({ length: 35 }, (_, i) => Math.sin(i));
    expect(forward(copy, input).output).toEqual(forward(net, input).output);
  });

  it('decode rifiuta un genoma della lunghezza sbagliata', () => {
    expect(() => decode(new Float64Array(10), BRAIN_SHAPE)).toThrow(RangeError);
  });
});

describe('backprop: gradient check', () => {
  /**
   * Confronta il gradiente analitico (backprop) con quello numerico,
   * calcolato con le differenze centrali:
   *
   *     ∂L/∂w ≈ (L(w + ε) - L(w - ε)) / 2ε
   *
   * Se backprop è corretto, i due valori coincidono fino a ~1e-7.
   */
  function gradientCheck(shape: NetworkShape, seed: number, loss: Loss = mse, oneHotTarget = false): number {
    const rng = new Rng(seed);
    const net = createNetwork(shape, rng);
    // bias non nulli, per verificare anche il loro gradiente in un caso generico
    for (const layer of net.layers) {
      for (let i = 0; i < layer.biases.length; i += 1) {
        layer.biases[i] = rng.range(-0.5, 0.5);
      }
    }
    const sample: Sample = {
      input: Array.from({ length: shape.sizes[0]! }, () => rng.range(-1, 1)),
      target: oneHotTarget
        ? Array.from({ length: shape.sizes.at(-1)! }, (_, i) => (i === 1 ? 1 : 0))
        : Array.from({ length: shape.sizes.at(-1)! }, () => rng.range(-1, 1)),
    };

    const analytic = flattenGradients(backward(net, forward(net, sample.input), sample.target, loss), shape);

    const genome = encode(net);
    const eps = 1e-5;
    let worst = 0;
    for (let i = 0; i < genome.length; i += 1) {
      const original = genome[i]!;
      genome[i] = original + eps;
      const lossPlus = sampleLoss(decode(genome, shape), sample, loss);
      genome[i] = original - eps;
      const lossMinus = sampleLoss(decode(genome, shape), sample, loss);
      genome[i] = original;

      const numeric = (lossPlus - lossMinus) / (2 * eps);
      const a = analytic[i]!;
      // errore relativo, con un minimo al denominatore per i gradienti quasi nulli
      const relError = Math.abs(a - numeric) / Math.max(1e-8, Math.abs(a) + Math.abs(numeric));
      worst = Math.max(worst, relError);
    }
    return worst;
  }

  const cases: Array<[string, NetworkShape]> = [
    ['tanh → linear (come il nano)', { sizes: [5, 4, 3], activations: ['tanh', 'linear'] }],
    ['sigmoid → sigmoid', { sizes: [3, 6, 2], activations: ['sigmoid', 'sigmoid'] }],
    ['relu → tanh', { sizes: [4, 5, 2], activations: ['relu', 'tanh'] }],
    ['tre strati nascosti', { sizes: [3, 4, 4, 4, 2], activations: ['tanh', 'relu', 'sigmoid', 'linear'] as ActivationName[] }],
  ];

  for (const [name, shape] of cases) {
    it(`gradiente analitico ≈ numerico: ${name}`, () => {
      expect(gradientCheck(shape, 11)).toBeLessThan(1e-6);
    });
  }

  it('anche sulla forma reale del cervello del nano (497 parametri)', () => {
    expect(gradientCheck(BRAIN_SHAPE, 5)).toBeLessThan(1e-6);
  });

  it('cross-entropy su softmax: gradiente analitico ≈ numerico', () => {
    expect(gradientCheck(BRAIN_SHAPE, 6, softmaxCrossEntropy, true)).toBeLessThan(1e-6);
  });
});

describe('training: XOR', () => {
  /**
   * XOR non è separabile linearmente: nessuna retta divide i casi 0 dai casi 1.
   * Una rete senza strato nascosto non può impararlo; con uno strato nascosto sì.
   */
  const XOR: Sample[] = [
    { input: [0, 0], target: [0] },
    { input: [0, 1], target: [1] },
    { input: [1, 0], target: [1] },
    { input: [1, 1], target: [0] },
  ];

  it('impara lo XOR con loss < 0.01', () => {
    const net = createNetwork({ sizes: [2, 4, 1], activations: ['tanh', 'sigmoid'] }, new Rng(2026));
    const initialLoss = datasetLoss(net, XOR);

    let epochs = 0;
    while (datasetLoss(net, XOR) >= 0.01 && epochs < 20_000) {
      trainBatch(net, XOR, 1.0);
      epochs += 1;
    }

    const finalLoss = datasetLoss(net, XOR);
    expect(finalLoss).toBeLessThan(0.01);
    expect(finalLoss).toBeLessThan(initialLoss);
    for (const { input, target } of XOR) {
      expect(Math.round(forward(net, input).output[0]!)).toBe(target[0]);
    }
  });

  it('senza strato nascosto non ci riesce (controprova)', () => {
    const net = createNetwork({ sizes: [2, 1], activations: ['sigmoid'] }, new Rng(2026));
    for (let epoch = 0; epoch < 5_000; epoch += 1) {
      trainBatch(net, XOR, 1.0);
    }
    expect(datasetLoss(net, XOR)).toBeGreaterThan(0.2);
  });
});

describe('classificazione: softmax e cross-entropy', () => {
  it('softmax dà probabilità positive con somma 1, anche con valori enormi', () => {
    const p = softmax([1000, 1001, 999]);
    expect(p.reduce((a, b) => a + b, 0)).toBeCloseTo(1);
    expect(argmax(p)).toBe(1);
    expect([...p].every((v) => v > 0 && Number.isFinite(v))).toBe(true);
  });

  it('impara a separare tre gruppi di punti', () => {
    const rng = new Rng(3);
    const centers = [[-1, -1], [1, -1], [0, 1]];
    const data: Sample[] = Array.from({ length: 150 }, (_, i) => {
      const c = i % 3;
      return {
        input: [centers[c]![0]! + rng.gaussian(0, 0.25), centers[c]![1]! + rng.gaussian(0, 0.25)],
        target: [0, 1, 2].map((k) => (k === c ? 1 : 0)),
      };
    });
    const net = createNetwork({ sizes: [2, 6, 3], activations: ['tanh', 'linear'] }, new Rng(4));
    for (let epoch = 0; epoch < 300; epoch += 1) {
      trainBatch(net, data, 0.5, softmaxCrossEntropy);
    }
    const correct = data.filter((s) => argmax(forward(net, s.input).output) === argmax(s.target)).length;
    expect(correct / data.length).toBeGreaterThan(0.95);
  });
});
