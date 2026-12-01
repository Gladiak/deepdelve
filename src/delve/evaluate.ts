/**
 * Playing the clan's games, separated from the clan (DESIGN.md §11.15).
 *
 * A game is a pure function: its result depends only on the genome, the
 * network's shape, the purchases and the level variant, and a variant is
 * regenerated from its key (clan seed, level, kind, variant) without any
 * shared random state. So the games of a generation can be played anywhere
 * and in any order, for example spread over several worker threads, as long
 * as the clan reads the results back in a fixed order: the outcome is the
 * same, bit for bit, as playing them one after the other.
 *
 * The clan describes what it wants played as a `PlayBatch` (every genome on
 * every level) and an `Evaluator` returns one `PlayOutcome` per pair. Here is
 * the evaluator that plays in the same thread; it is the reference the
 * parallel ones are tested against.
 */

import type { NetworkShape } from '../nn/network.ts';
import type { DeathCause } from '../world/world.ts';
import type { Level, VariantKind } from './levels.ts';
import { delveBrain, DelveRun, type RunResult } from './run.ts';
import { sensesOf, worldWith, type Upgrades } from './shop.ts';

/** Which variant to play: enough to regenerate the level anywhere. */
export interface LevelKey {
  readonly level: number;
  readonly kind: VariantKind;
  readonly variant: number;
}

/** What the games of a batch have in common. */
export interface PlayContext {
  readonly seed: number;
  readonly shape: NetworkShape;
  readonly upgrades: Upgrades;
}

/** Every genome plays every level. */
export interface PlayBatch {
  readonly context: PlayContext;
  readonly genomes: readonly Float64Array[];
  readonly levels: readonly LevelKey[];
}

/** The part of a game's result the clan uses (small, so it travels cheaply between threads). */
export interface PlayOutcome {
  readonly fitness: number;
  readonly gold: number;
  readonly arrived: boolean;
  readonly deathCause: DeathCause | null;
}

/** `outcomes[g][l]`: genome `g` of the batch on level `l`. */
export type BatchOutcomes = PlayOutcome[][];

export interface Evaluator {
  evaluate(batch: PlayBatch): BatchOutcomes;
}

/** An evaluator that plays somewhere else (other threads) and answers later. */
export interface AsyncEvaluator {
  evaluate(batch: PlayBatch): Promise<BatchOutcomes>;
}

/** A game of a genome on a level, with the clan's senses and tools. */
export function playGame(genome: ArrayLike<number>, shape: NetworkShape, upgrades: Upgrades, level: Level): RunResult {
  const run = new DelveRun(level, [delveBrain(genome, shape)], sensesOf(upgrades), worldWith(level.params.world, upgrades));
  run.run();
  return run.result(0);
}

export function outcomeOf(result: RunResult): PlayOutcome {
  return { fitness: result.fitness, gold: result.gold, arrived: result.arrived, deathCause: result.deathCause };
}

/** Plays the batch in this thread, one game after the other. `levelOf` finds (or builds) a variant. */
export class LocalEvaluator implements Evaluator {
  private readonly levelOf: (key: LevelKey, seed: number) => Level;

  constructor(levelOf: (key: LevelKey, seed: number) => Level) {
    this.levelOf = levelOf;
  }

  evaluate(batch: PlayBatch): BatchOutcomes {
    const { seed, shape, upgrades } = batch.context;
    const levels = batch.levels.map((key) => this.levelOf(key, seed));
    return batch.genomes.map((genome) => levels.map((level) => outcomeOf(playGame(genome, shape, upgrades, level))));
  }
}
