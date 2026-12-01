/**
 * Seeded random number generator.
 *
 * Every stochastic part of the project receives an explicitly passed `Rng`:
 * no `Math.random()`, so every run is reproducible from its seed.
 *
 * The algorithm is mulberry32, ported from nodeDwarves (`src/session_random.js`).
 * It is small, fast and has a state of only 32 bits, which can be saved and
 * restored with `getState()` / `fromState()`.
 */

const UINT32_RANGE = 4294967296; // 2^32

export interface RngState {
  readonly seed: number;
  readonly state: number;
  readonly draws: number;
}

export class Rng {
  readonly seed: number;
  private state: number;
  private drawCount: number;

  constructor(seed: number) {
    if (!Number.isInteger(seed) || seed < 0 || seed > 0xffffffff) {
      throw new RangeError(`The seed must be an integer between 0 and 2^32-1, got ${seed}`);
    }
    this.seed = seed;
    this.state = seed;
    this.drawCount = 0;
  }

  /** Recreates a generator exactly at the point where it was saved. */
  static fromState(saved: RngState): Rng {
    const rng = new Rng(saved.seed);
    rng.state = saved.state >>> 0;
    rng.drawCount = saved.draws;
    return rng;
  }

  getState(): RngState {
    return { seed: this.seed, state: this.state, draws: this.drawCount };
  }

  /** Number of draws made so far (useful for debugging reproducibility). */
  get draws(): number {
    return this.drawCount;
  }

  /** Uniform float in [0, 1). Basic mulberry32 step. */
  next(): number {
    this.state = (this.state + 0x6d2b79f5) >>> 0;
    this.drawCount += 1;
    let t = this.state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / UINT32_RANGE;
  }

  /** Uniform float in [min, max). */
  range(min: number, max: number): number {
    return min + (max - min) * this.next();
  }

  /** Uniform integer in [min, max], both ends included. */
  int(min: number, max: number): number {
    if (!Number.isInteger(min) || !Number.isInteger(max) || max < min) {
      throw new RangeError(`Invalid integer range: [${min}, ${max}]`);
    }
    return min + Math.floor(this.next() * (max - min + 1));
  }

  /** true with probability p. */
  chance(p: number): boolean {
    return this.next() < p;
  }

  /**
   * Sample from a normal N(mean, sigma²) with the Box–Muller transform.
   *
   * From two uniforms u1, u2 in (0, 1]:
   *   z = sqrt(-2 ln u1) · cos(2π u2)  is distributed as N(0, 1).
   * The transform produces two of them; for simplicity we use only one
   * and discard the other, so the state depends only on the number of calls.
   */
  gaussian(mean = 0, sigma = 1): number {
    const u1 = 1 - this.next(); // in (0, 1]: avoids log(0)
    const u2 = this.next();
    const z = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
    return mean + sigma * z;
  }

  /** Random element of a non-empty array. */
  pick<T>(items: readonly T[]): T {
    if (items.length === 0) {
      throw new RangeError('pick() on an empty array');
    }
    return items[this.int(0, items.length - 1)] as T;
  }

  /** Shuffles the array in place (Fisher–Yates) and returns it. */
  shuffle<T>(items: T[]): T[] {
    for (let i = items.length - 1; i > 0; i -= 1) {
      const j = this.int(0, i);
      const tmp = items[i] as T;
      items[i] = items[j] as T;
      items[j] = tmp;
    }
    return items;
  }
}

/**
 * Derives a 32-bit seed from a base seed and a list of "labels"
 * (e.g. `deriveSeed(runSeed, 'map', generation, mapIndex)`).
 *
 * Uses the FNV-1a hash (the same one used in nodeDwarves for place names):
 * different labels give independent streams, always reproducible.
 */
export function deriveSeed(base: number, ...parts: ReadonlyArray<string | number>): number {
  const FNV_OFFSET = 2166136261;
  const FNV_PRIME = 16777619;
  let hash = FNV_OFFSET;
  const text = [base, ...parts].join('|');
  for (let i = 0; i < text.length; i += 1) {
    hash ^= text.charCodeAt(i);
    hash = Math.imul(hash, FNV_PRIME);
  }
  return hash >>> 0;
}
