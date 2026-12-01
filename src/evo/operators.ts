/**
 * Genetic operators (DESIGN.md §5.2). They work on flat genomes:
 * they know nothing about networks, layers or dwarves.
 */

import type { Rng } from '../rng.ts';

/**
 * Tournament selection: draws `k` individuals at random (with replacement) and
 * returns the index of the best one. With a small k even mediocre individuals
 * have some chance (diversity); with a large k the best one almost always
 * wins (high selective pressure).
 */
export function tournamentSelect(fitness: readonly number[], k: number, rng: Rng): number {
  let best = rng.int(0, fitness.length - 1);
  for (let i = 1; i < k; i += 1) {
    const challenger = rng.int(0, fitness.length - 1);
    if ((fitness[challenger] as number) > (fitness[best] as number)) {
      best = challenger;
    }
  }
  return best;
}

/** Uniform crossover: each gene of the child comes, by a coin flip, from one of the two parents. */
export function uniformCrossover(a: Float64Array, b: Float64Array, rng: Rng): Float64Array {
  if (a.length !== b.length) {
    throw new RangeError('Crossover between genomes of different length');
  }
  const child = new Float64Array(a.length);
  for (let i = 0; i < a.length; i += 1) {
    child[i] = rng.next() < 0.5 ? (a[i] as number) : (b[i] as number);
  }
  return child;
}

/** One-point crossover: the genes before the cut come from `a`, those after it from `b`. */
export function onePointCrossover(a: Float64Array, b: Float64Array, rng: Rng): Float64Array {
  if (a.length !== b.length) {
    throw new RangeError('Crossover between genomes of different length');
  }
  const cut = rng.int(1, a.length - 1);
  const child = a.slice();
  child.set(b.subarray(cut), cut);
  return child;
}

/**
 * In-place Gaussian mutation: each gene, with probability `rate`,
 * receives a small noise N(0, sigma). Returns how many genes it changed.
 */
export function mutateInPlace(genome: Float64Array, rate: number, sigma: number, rng: Rng, scale?: ArrayLike<number>): number {
  let mutated = 0;
  for (let i = 0; i < genome.length; i += 1) {
    if (rng.next() < rate) {
      // `scale` (optional) multiplies sigma gene by gene: genes that live on a
      // different scale (e.g. a layer whose weights were shrunk) mutate in proportion
      genome[i] = (genome[i] as number) + rng.gaussian(0, sigma * (scale ? (scale[i] as number) : 1));
      mutated += 1;
    }
  }
  return mutated;
}
