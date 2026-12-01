import { describe, expect, it } from 'vitest';
import { deriveSeed, Rng } from '../src/rng.ts';

function sequence(rng: Rng, n: number): number[] {
  return Array.from({ length: n }, () => rng.next());
}

describe('Rng', () => {
  it('stesso seed → stessa sequenza', () => {
    expect(sequence(new Rng(42), 100)).toEqual(sequence(new Rng(42), 100));
  });

  it('seed diversi → sequenze diverse', () => {
    expect(sequence(new Rng(1), 10)).not.toEqual(sequence(new Rng(2), 10));
  });

  it('accetta il seed 0 e rifiuta seed non validi', () => {
    expect(() => new Rng(0)).not.toThrow();
    expect(() => new Rng(-1)).toThrow(RangeError);
    expect(() => new Rng(1.5)).toThrow(RangeError);
    expect(() => new Rng(2 ** 32)).toThrow(RangeError);
  });

  it('riproduce lo stream di mulberry32 di nodeDwarves', () => {
    // Implementazione di riferimento, copiata da nodeDwarves/src/session_random.js
    let state = 12345;
    const reference = (): number => {
      state = (state + 0x6d2b79f5) >>> 0;
      let value = state;
      value = Math.imul(value ^ (value >>> 15), value | 1);
      value ^= value + Math.imul(value ^ (value >>> 7), value | 61);
      return ((value ^ (value >>> 14)) >>> 0) / 4294967296;
    };
    const rng = new Rng(12345);
    for (let i = 0; i < 50; i += 1) {
      expect(rng.next()).toBe(reference());
    }
  });

  it('next() resta in [0, 1)', () => {
    const rng = new Rng(7);
    for (let i = 0; i < 10_000; i += 1) {
      const x = rng.next();
      expect(x).toBeGreaterThanOrEqual(0);
      expect(x).toBeLessThan(1);
    }
  });

  it('int() copre tutto l\'intervallo, estremi inclusi', () => {
    const rng = new Rng(3);
    const seen = new Set<number>();
    for (let i = 0; i < 2_000; i += 1) {
      const v = rng.int(-2, 3);
      expect(v).toBeGreaterThanOrEqual(-2);
      expect(v).toBeLessThanOrEqual(3);
      seen.add(v);
    }
    expect([...seen].sort((a, b) => a - b)).toEqual([-2, -1, 0, 1, 2, 3]);
  });

  it('gaussian() ha media e deviazione standard attese', () => {
    const rng = new Rng(99);
    const n = 50_000;
    const xs = Array.from({ length: n }, () => rng.gaussian(2, 0.5));
    const mean = xs.reduce((s, x) => s + x, 0) / n;
    const variance = xs.reduce((s, x) => s + (x - mean) ** 2, 0) / n;
    expect(mean).toBeCloseTo(2, 1);
    expect(Math.sqrt(variance)).toBeCloseTo(0.5, 1);
  });

  it('getState/fromState riprende la sequenza dallo stesso punto', () => {
    const rng = new Rng(2024);
    sequence(rng, 17);
    const saved = rng.getState();
    expect(saved.draws).toBe(17);
    const expected = sequence(rng, 20);
    expect(sequence(Rng.fromState(saved), 20)).toEqual(expected);
  });

  it('shuffle() è una permutazione deterministica', () => {
    const a = new Rng(5).shuffle([1, 2, 3, 4, 5, 6, 7, 8]);
    const b = new Rng(5).shuffle([1, 2, 3, 4, 5, 6, 7, 8]);
    expect(a).toEqual(b);
    expect([...a].sort()).toEqual([1, 2, 3, 4, 5, 6, 7, 8]);
  });
});

describe('deriveSeed', () => {
  it('è deterministico e distingue le etichette', () => {
    expect(deriveSeed(1, 'map', 3)).toBe(deriveSeed(1, 'map', 3));
    expect(deriveSeed(1, 'map', 3)).not.toBe(deriveSeed(1, 'map', 4));
    expect(deriveSeed(1, 'map', 3)).not.toBe(deriveSeed(2, 'map', 3));
  });

  it('produce un intero a 32 bit senza segno', () => {
    const s = deriveSeed(123, 'pop', 0);
    expect(Number.isInteger(s)).toBe(true);
    expect(s).toBeGreaterThanOrEqual(0);
    expect(s).toBeLessThanOrEqual(0xffffffff);
  });
});
