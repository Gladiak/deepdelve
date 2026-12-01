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

  it('matVec computes M · x', () => {
    expect([...matVec(m, vectorFrom([1, 0, -1]))]).toEqual([-2, -2]);
  });

  it('matTVec computes Mᵀ · x', () => {
    expect([...matTVec(m, vectorFrom([1, 1]))]).toEqual([5, 7, 9]);
  });

  it('argmax returns the first maximum', () => {
    expect(argmax([0.1, 0.9, 0.9, -1])).toBe(1);
  });
});

describe('network', () => {
  it('the dwarf brain has 497 parameters', () => {
    expect(BRAIN_SHAPE.sizes).toEqual([35, 12, 5]);
    expect(parameterCount(BRAIN_SHAPE)).toBe(497);
  });

  it('Xavier: weights within ±sqrt(6/(in+out)) and zero biases', () => {
    const net = createNetwork(BRAIN_SHAPE, new Rng(1));
    const limit1 = Math.sqrt(6 / (35 + 12));
    for (const w of net.layers[0]!.weights.data) {
      expect(Math.abs(w)).toBeLessThanOrEqual(limit1);
    }
    expect([...net.layers[0]!.biases].every((b) => b === 0)).toBe(true);
  });

  it('same seed → same network', () => {
    expect(encode(createNetwork(BRAIN_SHAPE, new Rng(8)))).toEqual(encode(createNetwork(BRAIN_SHAPE, new Rng(8))));
  });

  it('forward returns the activations of every layer', () => {
    const net = createNetwork(BRAIN_SHAPE, new Rng(2));
    const result = forward(net, new Array(35).fill(0.5));
    expect(result.activations.map((a) => a.length)).toEqual([35, 12, 5]);
    expect(result.preActivations.map((z) => z.length)).toEqual([12, 5]);
    expect(result.output).toBe(result.activations[2]);
    // tanh hidden layer: values in (-1, 1)
    for (const a of result.activations[1]!) {
      expect(Math.abs(a)).toBeLessThan(1);
    }
  });

  it('encode → decode returns an identical network', () => {
    const net = createNetwork(BRAIN_SHAPE, new Rng(3));
    const genome = encode(net);
    expect(genome).toHaveLength(497);
    const copy = decode(genome, BRAIN_SHAPE);
    expect(encode(copy)).toEqual(genome);
    const input = Array.from({ length: 35 }, (_, i) => Math.sin(i));
    expect(forward(copy, input).output).toEqual(forward(net, input).output);
  });

  it('decode rejects a genome of the wrong length', () => {
    expect(() => decode(new Float64Array(10), BRAIN_SHAPE)).toThrow(RangeError);
  });
});

describe('backprop: gradient check', () => {
  /**
   * Compares the analytic gradient (backprop) with the numeric one,
   * computed with central differences:
   *
   *     ∂L/∂w ≈ (L(w + ε) - L(w - ε)) / 2ε
   *
   * If backprop is correct, the two values agree up to ~1e-7.
   */
  function gradientCheck(shape: NetworkShape, seed: number, loss: Loss = mse, oneHotTarget = false): number {
    const rng = new Rng(seed);
    const net = createNetwork(shape, rng);
    // non-zero biases, to also check their gradient in a generic case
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
      // relative error, with a floor on the denominator for near-zero gradients
      const relError = Math.abs(a - numeric) / Math.max(1e-8, Math.abs(a) + Math.abs(numeric));
      worst = Math.max(worst, relError);
    }
    return worst;
  }

  const cases: Array<[string, NetworkShape]> = [
    ['tanh → linear (like the dwarf)', { sizes: [5, 4, 3], activations: ['tanh', 'linear'] }],
    ['sigmoid → sigmoid', { sizes: [3, 6, 2], activations: ['sigmoid', 'sigmoid'] }],
    ['relu → tanh', { sizes: [4, 5, 2], activations: ['relu', 'tanh'] }],
    ['three hidden layers', { sizes: [3, 4, 4, 4, 2], activations: ['tanh', 'relu', 'sigmoid', 'linear'] as ActivationName[] }],
  ];

  for (const [name, shape] of cases) {
    it(`analytic gradient ≈ numeric: ${name}`, () => {
      expect(gradientCheck(shape, 11)).toBeLessThan(1e-6);
    });
  }

  it('also on the real shape of the dwarf brain (497 parameters)', () => {
    expect(gradientCheck(BRAIN_SHAPE, 5)).toBeLessThan(1e-6);
  });

  it('cross-entropy over softmax: analytic gradient ≈ numeric', () => {
    expect(gradientCheck(BRAIN_SHAPE, 6, softmaxCrossEntropy, true)).toBeLessThan(1e-6);
  });
});

describe('training: XOR', () => {
  /**
   * XOR is not linearly separable: no straight line separates the 0 cases from the 1 cases.
   * A network without a hidden layer cannot learn it; with one hidden layer it can.
   */
  const XOR: Sample[] = [
    { input: [0, 0], target: [0] },
    { input: [0, 1], target: [1] },
    { input: [1, 0], target: [1] },
    { input: [1, 1], target: [0] },
  ];

  it('learns XOR with loss < 0.01', () => {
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

  it('fails without a hidden layer (counter-check)', () => {
    const net = createNetwork({ sizes: [2, 1], activations: ['sigmoid'] }, new Rng(2026));
    for (let epoch = 0; epoch < 5_000; epoch += 1) {
      trainBatch(net, XOR, 1.0);
    }
    expect(datasetLoss(net, XOR)).toBeGreaterThan(0.2);
  });
});

describe('classification: softmax and cross-entropy', () => {
  it('softmax gives positive probabilities summing to 1, even with huge values', () => {
    const p = softmax([1000, 1001, 999]);
    expect(p.reduce((a, b) => a + b, 0)).toBeCloseTo(1);
    expect(argmax(p)).toBe(1);
    expect([...p].every((v) => v > 0 && Number.isFinite(v))).toBe(true);
  });

  it('learns to separate three clusters of points', () => {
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
