/**
 * One worker of the pool (see `pool.ts`): it plays the games of a batch.
 *
 * The genomes and the results live in shared memory. The worker takes the
 * next group of dwarves from a shared counter (`Atomics.add`) until there
 * are none left, so a fast core simply takes more groups than a slow one.
 * Every result is written at the index of its game, so the order in which
 * the workers finish does not matter.
 */

import { parentPort } from 'node:worker_threads';
import { generateLevel, type Level } from './levels.ts';
import { encodeOutcome, OUTCOME_FIELDS, type PoolDone, type PoolRequest } from './pool.ts';
import { playGame } from './evaluate.ts';

if (!parentPort) {
  throw new Error('poolWorker.ts must be started as a worker_thread');
}
const port = parentPort;

/** Each worker builds the levels it needs from their keys and keeps the recent ones. */
const levels = new Map<string, Level>();
const LEVEL_CACHE = 400;

function levelOf(seed: number, level: number, kind: 'train' | 'exam', variant: number): Level {
  const key = `${seed}:${level}:${kind}:${variant}`;
  let found = levels.get(key);
  if (!found) {
    found = generateLevel(seed, level, kind, variant);
    if (levels.size >= LEVEL_CACHE) levels.delete(levels.keys().next().value!);
    levels.set(key, found);
  }
  return found;
}

port.on('message', (request: PoolRequest) => {
  try {
    const { seed, shape, upgrades } = request.context;
    const genomes = new Float64Array(request.genomes);
    const results = new Float64Array(request.results);
    const next = new Int32Array(request.next);
    const maps = request.levels.map((k) => levelOf(seed, k.level, k.kind, k.variant));
    for (;;) {
      const start = Atomics.add(next, 0, request.chunk);
      if (start >= request.count) break;
      const end = Math.min(request.count, start + request.chunk);
      for (let g = start; g < end; g += 1) {
        const genome = genomes.subarray(g * request.length, (g + 1) * request.length);
        for (let l = 0; l < maps.length; l += 1) {
          encodeOutcome(playGame(genome, shape, upgrades, maps[l]!), results, (g * maps.length + l) * OUTCOME_FIELDS);
        }
      }
    }
    Atomics.add(next, 1, 1); // after the results: publishes them to the pool
    port.postMessage({ id: request.id } satisfies PoolDone);
  } catch (error) {
    port.postMessage({ id: request.id, error: error instanceof Error ? error.message : String(error) } satisfies PoolDone);
  }
});
