/**
 * The worker pool: plays a generation's games on every core (DESIGN.md §11.15).
 *
 * The clan hands over a batch (genomes × level keys); the pool copies the
 * genomes into shared memory once, every worker (`poolWorker.ts`) takes
 * groups of dwarves from a shared counter and writes each game's result at
 * its own index. When all the workers are done, the results are read back
 * in the batch's order: the same outcomes as `LocalEvaluator`, bit for bit,
 * whatever the number of workers and whichever core finished first.
 *
 * Why a shared counter instead of equal slices: an M4 has performance and
 * efficiency cores, and an efficiency core does roughly half the work. With
 * equal slices every batch would wait for the slowest core; with small
 * groups taken on demand, the fast cores simply take more of them.
 */

import { availableParallelism } from 'node:os';
import { Worker } from 'node:worker_threads';
import type { DeathCause } from '../world/world.ts';
import type { AsyncEvaluator, BatchOutcomes, LevelKey, PlayBatch, PlayContext, PlayOutcome } from './evaluate.ts';
import type { RunResult } from './run.ts';

/** The message that starts a batch in a worker. */
export interface PoolRequest {
  readonly id: number;
  readonly context: PlayContext;
  readonly levels: readonly LevelKey[];
  /** Float64Array: `count` genomes of `length` numbers each. */
  readonly genomes: SharedArrayBuffer;
  /** Float64Array: OUTCOME_FIELDS numbers per game, game (g, l) at g·levels + l. */
  readonly results: SharedArrayBuffer;
  /**
   * Int32Array[2]: [0] the next genome nobody has taken yet, [1] how many
   * workers have finished writing. Both are touched only with Atomics, which
   * also makes the plain writes before them (genomes, results) visible to
   * the other side.
   */
  readonly next: SharedArrayBuffer;
  readonly count: number;
  readonly length: number;
  /** Genomes taken at a time. */
  readonly chunk: number;
}

/** A worker's answer: done, or the error that stopped it. */
export interface PoolDone {
  readonly id: number;
  readonly error?: string;
}

/** Per game: fitness, gold, arrived (0/1), cause of death (CAUSES index + 1, 0 = none). */
export const OUTCOME_FIELDS = 4;
const CAUSES: readonly DeathCause[] = ['energy', 'drowned', 'collapse'];

export function encodeOutcome(result: RunResult, into: Float64Array, at: number): void {
  into[at] = result.fitness;
  into[at + 1] = result.gold;
  into[at + 2] = result.arrived ? 1 : 0;
  into[at + 3] = result.deathCause === null ? 0 : CAUSES.indexOf(result.deathCause) + 1;
}

export function decodeOutcome(from: Float64Array, at: number): PlayOutcome {
  const cause = from[at + 3]!;
  return { fitness: from[at]!, gold: from[at + 1]!, arrived: from[at + 2] === 1, deathCause: cause === 0 ? null : CAUSES[cause - 1]! };
}

/** Workers by default: every core but one, which is left to the screen and the clan. */
export function defaultWorkers(): number {
  return Math.max(1, availableParallelism() - 1);
}

/** About this many groups per worker: small enough to balance fast and slow cores, big enough to keep the counter quiet. */
const CHUNKS_PER_WORKER = 4;

export class WorkerPool implements AsyncEvaluator {
  readonly size: number;
  private readonly workers: Worker[];
  private nextId = 1;
  private running: { id: number; waiting: number; resolve: () => void; reject: (error: Error) => void } | null = null;
  private failure: Error | null = null;
  // shared buffers, reused from batch to batch and grown when needed
  private genomes = new SharedArrayBuffer(0);
  private results = new SharedArrayBuffer(0);
  private readonly next = new SharedArrayBuffer(8);

  constructor(size = defaultWorkers()) {
    if (!Number.isInteger(size) || size < 1) throw new RangeError(`Invalid number of workers: ${size}`);
    this.size = size;
    this.workers = Array.from({ length: size }, () => {
      const worker = new Worker(new URL('./poolWorker.ts', import.meta.url));
      worker.on('message', (done: PoolDone) => this.onDone(done));
      worker.on('error', (error: Error) => this.fail(error));
      worker.on('exit', (code) => {
        if (code !== 0) this.fail(new Error(`A pool worker stopped with code ${code}`));
      });
      return worker;
    });
  }

  async evaluate(batch: PlayBatch): Promise<BatchOutcomes> {
    if (this.failure) throw this.failure;
    if (this.running) throw new Error('The pool plays one batch at a time');
    const count = batch.genomes.length;
    const levelCount = batch.levels.length;
    if (count === 0 || levelCount === 0) return batch.genomes.map(() => []);
    const length = batch.genomes[0]!.length;

    this.genomes = grown(this.genomes, count * length * 8);
    this.results = grown(this.results, count * levelCount * OUTCOME_FIELDS * 8);
    const genomes = new Float64Array(this.genomes, 0, count * length);
    batch.genomes.forEach((genome, g) => {
      if (genome.length !== length) throw new RangeError('All the genomes of a batch must have the same length');
      genomes.set(genome, g * length);
    });
    const counters = new Int32Array(this.next);
    Atomics.store(counters, 1, 0);
    Atomics.store(counters, 0, 0); // after the genomes: publishes them to the workers

    const id = this.nextId;
    this.nextId += 1;
    const request: PoolRequest = {
      id,
      context: batch.context,
      levels: batch.levels,
      genomes: this.genomes,
      results: this.results,
      next: this.next,
      count,
      length,
      chunk: Math.max(1, Math.ceil(count / (this.size * CHUNKS_PER_WORKER))),
    };
    await new Promise<void>((resolve, reject) => {
      this.running = { id, waiting: this.size, resolve, reject };
      for (const worker of this.workers) worker.postMessage(request);
    });

    if (Atomics.load(counters, 1) !== this.size) throw new Error('The pool lost track of a batch');
    const results = new Float64Array(this.results, 0, count * levelCount * OUTCOME_FIELDS);
    return batch.genomes.map((_, g) => batch.levels.map((_, l) => decodeOutcome(results, (g * levelCount + l) * OUTCOME_FIELDS)));
  }

  /** Stops the workers. A script must call it, or Node keeps running. */
  async close(): Promise<void> {
    this.failure ??= new Error('The pool is closed');
    await Promise.all(this.workers.map((w) => w.terminate()));
  }

  private onDone(done: PoolDone): void {
    const running = this.running;
    if (!running || done.id !== running.id) return;
    if (done.error !== undefined) {
      this.fail(new Error(`A pool worker failed: ${done.error}`));
      return;
    }
    running.waiting -= 1;
    if (running.waiting === 0) {
      this.running = null;
      running.resolve();
    }
  }

  private fail(error: Error): void {
    if (this.failure) return;
    this.failure = error;
    const running = this.running;
    this.running = null;
    running?.reject(error);
  }
}

/** A shared buffer of at least `bytes`, the same one if it is big enough. */
function grown(buffer: SharedArrayBuffer, bytes: number): SharedArrayBuffer {
  return buffer.byteLength >= bytes ? buffer : new SharedArrayBuffer(bytes);
}
