/**
 * Operatori genetici (DESIGN.md §5.2). Lavorano su genomi piatti:
 * non sanno nulla di reti, strati o nani.
 */

import type { Rng } from '../rng.ts';

/**
 * Selezione a torneo: estrae `k` individui a caso (con ripetizione) e
 * restituisce l'indice del migliore. Con k piccolo anche gli individui
 * mediocri hanno qualche possibilità (diversità); con k grande vince quasi
 * sempre il migliore (pressione selettiva alta).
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

/** Crossover uniforme: ogni gene del figlio viene, a testa o croce, da uno dei due genitori. */
export function uniformCrossover(a: Float64Array, b: Float64Array, rng: Rng): Float64Array {
  if (a.length !== b.length) {
    throw new RangeError('Crossover tra genomi di lunghezza diversa');
  }
  const child = new Float64Array(a.length);
  for (let i = 0; i < a.length; i += 1) {
    child[i] = rng.next() < 0.5 ? (a[i] as number) : (b[i] as number);
  }
  return child;
}

/** Crossover a un punto: i geni prima del taglio da `a`, quelli dopo da `b`. */
export function onePointCrossover(a: Float64Array, b: Float64Array, rng: Rng): Float64Array {
  if (a.length !== b.length) {
    throw new RangeError('Crossover tra genomi di lunghezza diversa');
  }
  const cut = rng.int(1, a.length - 1);
  const child = a.slice();
  child.set(b.subarray(cut), cut);
  return child;
}

/**
 * Mutazione gaussiana sul posto: ogni gene, con probabilità `rate`,
 * riceve un piccolo rumore N(0, sigma). Restituisce quanti geni ha cambiato.
 */
export function mutateInPlace(genome: Float64Array, rate: number, sigma: number, rng: Rng): number {
  let mutated = 0;
  for (let i = 0; i < genome.length; i += 1) {
    if (rng.next() < rate) {
      genome[i] = (genome[i] as number) + rng.gaussian(0, sigma);
      mutated += 1;
    }
  }
  return mutated;
}
