/**
 * Messages between the page and the evolution Worker.
 * Genomes travel as arrays of numbers (serializable with structured clone).
 */

import type { ScenarioId } from '../config.ts';
import type { GenerationStats } from '../evo/population.ts';
import type { NeatGenome } from '../neat/genome.ts';

export type Algorithm = 'mlp' | 'neat';

export type WorkerRequest =
  /** New run: random population with this seed. */
  | { readonly type: 'init'; readonly runSeed: number; readonly scenario: ScenarioId; readonly algorithm: Algorithm }
  /** Evolve `generations` generations, then send the best ones. */
  | { readonly type: 'run'; readonly generations: number; readonly topCount: number }
  /** Stops a running `run` at the end of the current generation. */
  | { readonly type: 'stop' };

export type TopGenome =
  | { readonly kind: 'mlp'; readonly genome: number[]; readonly fitness: number }
  | { readonly kind: 'neat'; readonly neat: NeatGenome; readonly fitness: number };

export type WorkerResponse =
  | { readonly type: 'ready'; readonly runSeed: number; readonly scenario: ScenarioId }
  /** Sent after every evaluated generation (for the chart). */
  | { readonly type: 'generation'; readonly stats: GenerationStats }
  /** End of a `run`: the best of the last evaluated generation, from the top down. */
  | {
      readonly type: 'done';
      readonly stats: GenerationStats;
      readonly top: readonly TopGenome[];
      readonly stopped: boolean;
    }
  | { readonly type: 'error'; readonly message: string };
