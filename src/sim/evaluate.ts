/**
 * Valutazione di un genoma: lo si fa giocare da solo su una o più mappe e
 * se ne misura la fitness (DESIGN.md §3.3, §5).
 *
 * `Episode` è una partita di un nano, avanzabile un tick alla volta: la usa
 * la valutazione veloce (fino alla fine, senza rendering) e la UI (un tick
 * per frame, con le attivazioni della rete per il pannello del cervello).
 */

import { readSensors } from '../agent/sensors.ts';
import { decide, type Decision } from '../agent/dwarf.ts';
import { DEFAULT_SIM_CONFIG, type SimConfig } from '../config.ts';
import { computeFitness, type EpisodeStats } from '../evo/fitness.ts';
import { decode, type Network } from '../nn/network.ts';
import { deriveSeed } from '../rng.ts';
import { generateMap, type GeneratedMap } from '../world/mapgen.ts';
import { createWorld, isOver, stepWorld, type Dwarf, type Outcome, type World } from '../world/world.ts';

export interface TickRecord {
  readonly tick: number;
  readonly input: Float64Array;
  readonly decision: Decision;
  readonly outcome: Outcome;
}

export class Episode {
  readonly world: World;
  readonly brain: Network;
  readonly config: SimConfig;
  last: TickRecord | null = null;

  constructor(brain: Network, map: GeneratedMap, config: SimConfig = DEFAULT_SIM_CONFIG) {
    this.brain = brain;
    this.config = config;
    this.world = createWorld(map, 1, config.world);
  }

  static fromGenome(genome: ArrayLike<number>, map: GeneratedMap, config: SimConfig = DEFAULT_SIM_CONFIG): Episode {
    return new Episode(decode(genome, config.brain), map, config);
  }

  get dwarf(): Dwarf {
    return this.world.dwarves[0]!;
  }

  get done(): boolean {
    return isOver(this.world);
  }

  /**
   * Un tick: sensori → decisione → regole del mondo.
   * Restituisce null se la partita è già finita.
   */
  step(): TickRecord | null {
    if (this.done) {
      return null;
    }
    const input = readSensors(this.world, this.dwarf, this.config.sensors);
    const decision = decide(this.brain, input);
    const tick = this.world.tick;
    const [outcome] = stepWorld(this.world, [decision.action]);
    this.last = { tick, input, decision, outcome: outcome ?? 'dead' };
    return this.last;
  }

  /** Gioca fino alla fine (MAX_TICKS o morte). */
  run(): EpisodeStats {
    while (!this.done) {
      this.step();
    }
    return this.stats();
  }

  stats(): EpisodeStats {
    return episodeStats(this.dwarf);
  }

  fitness(): number {
    return computeFitness(this.stats(), this.config.fitness);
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

export interface Evaluation {
  /** Media della fitness sulle mappe. */
  readonly fitness: number;
  readonly perMap: ReadonlyArray<EpisodeStats & { readonly fitness: number }>;
}

/** Fa giocare un genoma su ogni mappa (ciascuna da sola) e media la fitness. */
export function evaluateGenome(
  genome: ArrayLike<number>,
  maps: readonly GeneratedMap[],
  config: SimConfig = DEFAULT_SIM_CONFIG,
): Evaluation {
  const brain = decode(genome, config.brain);
  const perMap = maps.map((map) => {
    const episode = new Episode(brain, map, config);
    const stats = episode.run();
    return { ...stats, fitness: computeFitness(stats, config.fitness) };
  });
  const fitness = perMap.reduce((sum, m) => sum + m.fitness, 0) / perMap.length;
  return { fitness, perMap };
}

/** Seed delle mappe di una generazione: dipendono solo dal seed della run e dal numero di generazione. */
export function mapSeedsFor(runSeed: number, generation: number, count: number): number[] {
  return Array.from({ length: count }, (_, i) => deriveSeed(runSeed, 'map', generation, i));
}

export function mapsFor(runSeed: number, generation: number, config: SimConfig = DEFAULT_SIM_CONFIG): GeneratedMap[] {
  return mapSeedsFor(runSeed, generation, config.evolution.EVAL_MAPS).map((seed) =>
    generateMap(seed, config.world, config.map),
  );
}
