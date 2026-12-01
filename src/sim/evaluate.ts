/**
 * Partite e valutazione (DESIGN.md §3.3, §5).
 *
 * `Match` è una partita: uno o più nani nella stessa miniera, avanzabile un
 * tick alla volta. La usa la valutazione veloce (fino alla fine, senza
 * rendering) e la UI (un tick per frame, con le attivazioni dei cervelli).
 *
 * In ogni tick tutti i nani percepiscono il mondo *prima* che qualcuno agisca
 * (percezione simultanea), poi le azioni vengono applicate.
 */

import { readSensors } from '../agent/sensors.ts';
import { mlpBrainFromGenome, type Brain, type Decision } from '../agent/brain.ts';
import { DEFAULT_SIM_CONFIG, type SensorConfig, type SimConfig } from '../config.ts';
import { computeFitness, type EpisodeStats } from '../evo/fitness.ts';
import { deriveSeed, Rng } from '../rng.ts';
import { generateMap, type GeneratedMap } from '../world/mapgen.ts';
import { createWorld, isOver, stepWorld, type DeathCause, type Dwarf, type Outcome, type World } from '../world/world.ts';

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
   * Sensori di ogni nano. Di solito quelli dello scenario, ma nella stessa
   * miniera possono giocare cervelli che vedono in modo diverso (es. 3×3 e
   * raggi): ognuno deve ricevere l'input nel formato con cui è stato evoluto.
   */
  readonly sensors: readonly SensorConfig[];
  /** Ultima decisione di ogni nano (null prima del primo tick o dopo la morte). */
  readonly last: Array<TickRecord | null>;

  constructor(map: GeneratedMap, brains: readonly Brain[], config: SimConfig = DEFAULT_SIM_CONFIG, sensors?: readonly SensorConfig[]) {
    this.config = config;
    this.brains = brains;
    this.sensors = sensors ?? brains.map(() => config.sensors);
    if (this.sensors.length !== brains.length) {
      throw new RangeError('Serve una configurazione dei sensori per ogni nano');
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

  /** Un tick: sensori di tutti → decisioni → regole del mondo. false se la partita era già finita. */
  step(): boolean {
    if (this.done) {
      return false;
    }
    const tick = this.world.tick;
    const decisions = this.world.dwarves.map((dwarf, i) =>
      dwarf.alive ? this.brains[i]!.think(readSensors(this.world, dwarf, this.sensors[i]!)) : null,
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

  /** Gioca fino alla fine (MAX_TICKS o morte di tutti). */
  run(): void {
    while (this.step()) {
      // avanti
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
  /** Media della fitness sulle mappe. */
  readonly fitness: number;
  readonly perMap: readonly MapResult[];
}

function resultOf(match: Match, index: number): MapResult {
  return { ...match.stats(index), fitness: match.fitness(index), deathCause: match.dwarf(index).deathCause };
}

function summarize(perMap: MapResult[]): Evaluation {
  return { fitness: perMap.reduce((s, m) => s + m.fitness, 0) / Math.max(1, perMap.length), perMap };
}

/** Fa giocare un cervello da solo su ogni mappa e media la fitness. */
export function evaluateBrain(brain: Brain, maps: readonly GeneratedMap[], config: SimConfig = DEFAULT_SIM_CONFIG): Evaluation {
  return summarize(
    maps.map((map) => {
      const match = new Match(map, [brain], config);
      match.run();
      return resultOf(match, 0);
    }),
  );
}

/** Come `evaluateBrain`, per un genoma della rete a strati. */
export function evaluateGenome(genome: ArrayLike<number>, maps: readonly GeneratedMap[], config: SimConfig = DEFAULT_SIM_CONFIG): Evaluation {
  return evaluateBrain(mlpBrainFromGenome(genome, config), maps, config);
}

/**
 * Valuta un'intera popolazione. Con COMPETITORS = 1 ogni individuo gioca da
 * solo; altrimenti, su ogni mappa, la popolazione viene divisa a caso (ma in
 * modo riproducibile da `groupSeed`) in gruppi che condividono la miniera e
 * si contendono l'oro. Gruppi diversi su ogni mappa: la fitness media non
 * dipende troppo dagli avversari capitati.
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

/** Seed delle mappe di una generazione: dipendono solo dal seed della run e dal numero di generazione. */
export function mapSeedsFor(runSeed: number, generation: number, count: number): number[] {
  return Array.from({ length: count }, (_, i) => deriveSeed(runSeed, 'map', generation, i));
}

export function mapsFor(runSeed: number, generation: number, config: SimConfig = DEFAULT_SIM_CONFIG): GeneratedMap[] {
  return mapSeedsFor(runSeed, generation, config.evolution.EVAL_MAPS).map((seed) =>
    generateMap(seed, config.world, config.map),
  );
}

/** N mappe di prova mai usate in evoluzione (per confronti e report). */
export function testMaps(seed: number, count: number, config: SimConfig = DEFAULT_SIM_CONFIG): GeneratedMap[] {
  return Array.from({ length: count }, (_, i) => generateMap(deriveSeed(seed, 'test-map', i), config.world, config.map));
}
