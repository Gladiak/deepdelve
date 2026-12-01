/**
 * Popolazione e ciclo delle generazioni (DESIGN.md §5.1).
 *
 *   1. mappe della generazione da seed(run, generazione)
 *   2. valuta ogni individuo → fitness (media sulle mappe)
 *   3. ordina e registra le statistiche
 *   4. elitismo: i migliori ELITE passano invariati
 *   5. il resto: torneo → crossover → mutazione
 *   6. generazione successiva
 */

import { DEFAULT_SIM_CONFIG, type SimConfig } from '../config.ts';
import { brainShape, mlpBrainFromGenome } from '../agent/brain.ts';
import { createNetwork, encode, parameterCount } from '../nn/network.ts';
import { deriveSeed, Rng } from '../rng.ts';
import { evaluatePopulation, mapSeedsFor, mapsFor, type Evaluation } from '../sim/evaluate.ts';
import { mutateInPlace, onePointCrossover, tournamentSelect, uniformCrossover } from './operators.ts';

export interface Individual {
  readonly genome: Float64Array;
  fitness: number;
  evaluation: Evaluation | null;
}

export interface GenerationStats {
  readonly generation: number;
  readonly max: number;
  readonly mean: number;
  readonly median: number;
  readonly min: number;
  /** Oro medio (sulle mappe) del migliore e media della popolazione. */
  readonly bestGold: number;
  readonly meanGold: number;
  readonly bestExplored: number;
  readonly mapSeeds: readonly number[];
}

export interface GenerationResult {
  readonly stats: GenerationStats;
  /** Individui valutati, dal migliore al peggiore. */
  readonly ranked: readonly Individual[];
}

export class Population {
  readonly runSeed: number;
  readonly config: SimConfig;
  generation = 0;
  individuals: Individual[];
  private readonly rng: Rng;

  constructor(runSeed: number, config: SimConfig = DEFAULT_SIM_CONFIG, initialGenomes: readonly Float64Array[] = []) {
    this.runSeed = runSeed;
    this.config = config;
    this.rng = new Rng(deriveSeed(runSeed, 'evolution'));
    const size = config.evolution.POPULATION;
    const shape = brainShape(config);
    const expected = parameterCount(shape);
    this.individuals = [];
    for (let i = 0; i < size; i += 1) {
      const given = initialGenomes[i];
      if (given && given.length !== expected) {
        throw new RangeError(`Genoma iniziale di ${given.length} parametri, attesi ${expected}`);
      }
      const genome = given ? given.slice() : encode(createNetwork(shape, this.rng));
      this.individuals.push({ genome, fitness: 0, evaluation: null });
    }
  }

  /** Valuta tutti gli individui sulle mappe della generazione corrente e li ordina. */
  evaluate(): GenerationResult {
    const { EVAL_MAPS } = this.config.evolution;
    const maps = mapsFor(this.runSeed, this.generation, this.config);
    const evaluations = evaluatePopulation(
      (i) => mlpBrainFromGenome(this.individuals[i]!.genome, this.config),
      this.individuals.length,
      maps,
      this.config,
      deriveSeed(this.runSeed, 'groups', this.generation),
    );
    this.individuals.forEach((individual, i) => {
      individual.evaluation = evaluations[i]!;
      individual.fitness = individual.evaluation.fitness;
    });
    // ordinamento stabile: a parità di fitness resta l'ordine precedente (elite prima)
    this.individuals = this.individuals
      .map((individual, index) => ({ individual, index }))
      .sort((a, b) => b.individual.fitness - a.individual.fitness || a.index - b.index)
      .map(({ individual }) => individual);

    const fitness = this.individuals.map((ind) => ind.fitness);
    const gold = this.individuals.map((ind) => meanOf(ind.evaluation!.perMap.map((m) => m.gold)));
    const best = this.individuals[0]!;
    const stats: GenerationStats = {
      generation: this.generation,
      max: fitness[0] ?? 0,
      mean: meanOf(fitness),
      median: medianOfSorted([...fitness].reverse()),
      min: fitness.at(-1) ?? 0,
      bestGold: meanOf(best.evaluation!.perMap.map((m) => m.gold)),
      meanGold: meanOf(gold),
      bestExplored: meanOf(best.evaluation!.perMap.map((m) => m.explored)),
      mapSeeds: mapSeedsFor(this.runSeed, this.generation, EVAL_MAPS),
    };
    return { stats, ranked: [...this.individuals] };
  }

  /** Crea la generazione successiva a partire dagli individui già valutati e ordinati. */
  breed(): void {
    const { POPULATION, ELITE, TOURNAMENT_K, MUT_RATE, MUT_SIGMA, CROSSOVER } = this.config.evolution;
    const crossover = CROSSOVER === 'onePoint' ? onePointCrossover : uniformCrossover;
    const fitness = this.individuals.map((ind) => ind.fitness);
    const next: Individual[] = [];

    for (let i = 0; i < Math.min(ELITE, this.individuals.length); i += 1) {
      next.push({ genome: this.individuals[i]!.genome.slice(), fitness: 0, evaluation: null });
    }
    while (next.length < POPULATION) {
      const a = this.individuals[tournamentSelect(fitness, TOURNAMENT_K, this.rng)]!;
      const b = this.individuals[tournamentSelect(fitness, TOURNAMENT_K, this.rng)]!;
      const child = crossover(a.genome, b.genome, this.rng);
      mutateInPlace(child, MUT_RATE, MUT_SIGMA, this.rng);
      next.push({ genome: child, fitness: 0, evaluation: null });
    }
    this.individuals = next;
    this.generation += 1;
  }

  /** Una generazione completa: valuta, poi prepara la successiva. */
  step(): GenerationResult {
    const result = this.evaluate();
    this.breed();
    return result;
  }
}

function meanOf(values: readonly number[]): number {
  return values.length === 0 ? 0 : values.reduce((s, v) => s + v, 0) / values.length;
}

function medianOfSorted(ascending: readonly number[]): number {
  const n = ascending.length;
  if (n === 0) {
    return 0;
  }
  const mid = Math.floor(n / 2);
  return n % 2 === 1 ? (ascending[mid] as number) : ((ascending[mid - 1] as number) + (ascending[mid] as number)) / 2;
}
