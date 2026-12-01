/**
 * Games and evaluation (DESIGN.md §3.3, §5).
 *
 * `Match` is a game: one or more dwarves in the same mine, advanced one tick
 * at a time. The fast evaluation uses it (to the end, no rendering) and so
 * does the UI (one tick per frame, with the brains' activations).
 *
 * On every tick all the dwarves perceive the world *before* anyone acts
 * (simultaneous perception), then the actions are applied.
 */

import { readSensors } from '../agent/sensors.ts';
import { mlpBrainFromGenome, type Brain, type Decision } from '../agent/brain.ts';
import { DEFAULT_SIM_CONFIG, type SensorConfig, type SimConfig } from '../config.ts';
import { computeFitness, type EpisodeStats } from '../evo/fitness.ts';
import { deriveSeed, Rng } from '../rng.ts';
import { generateMap, type GeneratedMap } from '../world/mapgen.ts';
import { createWorld, isActive, isOver, stepWorld, type DeathCause, type Dwarf, type Outcome, type World } from '../world/world.ts';

export interface TickRecord {
  readonly tick: number;
  readonly decision: Decision;
  readonly outcome: Outcome;
}

export class Match {
  readonly world: World;
  readonly brains: readonly Brain[];
  readonly config: SimConfig;
  /**
   * Each dwarf's sensors. Usually the scenario's, but brains that see
   * differently (e.g. 3×3 and rays) can play in the same mine: each one must
   * get its input in the format it was evolved with.
   */
  readonly sensors: readonly SensorConfig[];
  /** Each dwarf's last decision (null before the first tick or after death). */
  readonly last: Array<TickRecord | null>;

  constructor(map: GeneratedMap, brains: readonly Brain[], config: SimConfig = DEFAULT_SIM_CONFIG, sensors?: readonly SensorConfig[]) {
    this.config = config;
    this.brains = brains;
    this.sensors = sensors ?? brains.map(() => config.sensors);
    if (this.sensors.length !== brains.length) {
      throw new RangeError('A sensor configuration is needed for every dwarf');
    }
    this.world = createWorld(map, brains.length, config.world);
    this.last = brains.map(() => null);
    for (const brain of brains) {
      brain.reset();
    }
  }

  get done(): boolean {
    return isOver(this.world);
  }

  dwarf(index = 0): Dwarf {
    return this.world.dwarves[index]!;
  }

  /** One tick: everyone's sensors → decisions → world rules. false if the game was already over. */
  step(): boolean {
    if (this.done) {
      return false;
    }
    const tick = this.world.tick;
    const decisions = this.world.dwarves.map((dwarf, i) =>
      isActive(dwarf) ? this.brains[i]!.think(readSensors(this.world, dwarf, this.sensors[i]!)) : null,
    );
    const outcomes = stepWorld(
      this.world,
      decisions.map((d) => d?.action ?? 'IDLE'),
    );
    decisions.forEach((decision, i) => {
      if (decision) {
        this.last[i] = { tick, decision, outcome: outcomes[i] ?? 'dead' };
      }
    });
    return true;
  }

  /** Plays to the end (MAX_TICKS or everyone dead). */
  run(): void {
    while (this.step()) {
      // keep going
    }
  }

  stats(index = 0): EpisodeStats {
    return episodeStats(this.dwarf(index));
  }

  fitness(index = 0): number {
    return computeFitness(this.stats(index), this.config.fitness);
  }
}

export function episodeStats(dwarf: Dwarf): EpisodeStats {
  return {
    gold: dwarf.gold,
    explored: dwarf.uniqueVisited,
    idleTicks: dwarf.idleTicks,
    ticksAlive: dwarf.ticksAlive,
    digs: dwarf.digs,
    mushrooms: dwarf.mushroomsEaten,
  };
}

export type MapResult = EpisodeStats & { readonly fitness: number; readonly deathCause: DeathCause | null };

export interface Evaluation {
  /** Mean fitness over the maps. */
  readonly fitness: number;
  readonly perMap: readonly MapResult[];
}

function resultOf(match: Match, index: number): MapResult {
  return { ...match.stats(index), fitness: match.fitness(index), deathCause: match.dwarf(index).deathCause };
}

function summarize(perMap: MapResult[]): Evaluation {
  return { fitness: perMap.reduce((s, m) => s + m.fitness, 0) / Math.max(1, perMap.length), perMap };
}

/** Has a brain play alone on every map and averages the fitness. */
export function evaluateBrain(brain: Brain, maps: readonly GeneratedMap[], config: SimConfig = DEFAULT_SIM_CONFIG): Evaluation {
  return summarize(
    maps.map((map) => {
      const match = new Match(map, [brain], config);
      match.run();
      return resultOf(match, 0);
    }),
  );
}

/** Like `evaluateBrain`, for a layered-network genome. */
export function evaluateGenome(genome: ArrayLike<number>, maps: readonly GeneratedMap[], config: SimConfig = DEFAULT_SIM_CONFIG): Evaluation {
  return evaluateBrain(mlpBrainFromGenome(genome, config), maps, config);
}

/**
 * Evaluates a whole population. With COMPETITORS = 1 every individual plays
 * alone; otherwise, on every map, the population is split at random (but
 * reproducibly from `groupSeed`) into groups that share the mine and compete
 * for the gold. Different groups on every map: the mean fitness does not
 * depend too much on which opponents an individual happened to get.
 */
export function evaluatePopulation(
  makeBrain: (index: number) => Brain,
  count: number,
  maps: readonly GeneratedMap[],
  config: SimConfig = DEFAULT_SIM_CONFIG,
  groupSeed = 0,
): Evaluation[] {
  const results: MapResult[][] = Array.from({ length: count }, () => []);
  const groupSize = Math.max(1, Math.min(config.evolution.COMPETITORS, count));
  const brains = Array.from({ length: count }, (_, i) => makeBrain(i));

  maps.forEach((map, m) => {
    const order = Array.from({ length: count }, (_, i) => i);
    if (groupSize > 1) {
      new Rng(deriveSeed(groupSeed, 'groups', m)).shuffle(order);
    }
    for (let start = 0; start < count; start += groupSize) {
      const group = order.slice(start, start + groupSize);
      const match = new Match(map, group.map((i) => brains[i]!), config);
      match.run();
      group.forEach((individual, slot) => results[individual]!.push(resultOf(match, slot)));
    }
  });
  return results.map(summarize);
}

/** Map seeds of a generation: they depend only on the run seed and the generation number. */
export function mapSeedsFor(runSeed: number, generation: number, count: number): number[] {
  return Array.from({ length: count }, (_, i) => deriveSeed(runSeed, 'map', generation, i));
}

export function mapsFor(runSeed: number, generation: number, config: SimConfig = DEFAULT_SIM_CONFIG): GeneratedMap[] {
  return mapSeedsFor(runSeed, generation, config.evolution.EVAL_MAPS).map((seed) =>
    generateMap(seed, config.world, config.map),
  );
}

/** N test maps never used in evolution (for comparisons and reports). */
export function testMaps(seed: number, count: number, config: SimConfig = DEFAULT_SIM_CONFIG): GeneratedMap[] {
  return Array.from({ length: count }, (_, i) => generateMap(deriveSeed(seed, 'test-map', i), config.world, config.map));
}
