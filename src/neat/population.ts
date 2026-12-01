/**
 * Popolazione NEAT: speciazione, fitness condivisa, riproduzione per specie.
 *
 * Perché le specie? Una mutazione strutturale (un neurone nuovo) all'inizio
 * di solito *peggiora* la rete: i pesi attorno non sono ancora adattati. Se
 * competesse subito con tutta la popolazione sparirebbe. Le specie
 * raggruppano reti simili (distanza di compatibilità sotto soglia) e ogni
 * specie compete soprattutto al suo interno: le innovazioni hanno qualche
 * generazione per maturare.
 *
 * Fitness condivisa: la fitness di ogni individuo si divide per la
 * dimensione della sua specie, quindi nessuna specie può occupare tutta la
 * popolazione. I figli di ogni specie sono proporzionali alla sua fitness
 * condivisa totale.
 */

import { brainInputLabels } from '../agent/brain.ts';
import { ACTIONS, DEFAULT_SIM_CONFIG, type SimConfig } from '../config.ts';
import type { GenerationStats } from '../evo/population.ts';
import { deriveSeed, Rng } from '../rng.ts';
import { evaluatePopulation, mapSeedsFor, mapsFor, type Evaluation } from '../sim/evaluate.ts';
import {
  cloneGenome,
  compatibility,
  crossover,
  genomeSize,
  InnovationTracker,
  minimalGenome,
  mutate,
  NEAT,
  type NeatConfig,
  type NeatGenome,
} from './genome.ts';
import { NeatBrain } from './network.ts';

export interface NeatIndividual {
  readonly genome: NeatGenome;
  fitness: number;
  evaluation: Evaluation | null;
  species: number;
}

interface Species {
  readonly id: number;
  representative: NeatGenome;
  members: NeatIndividual[];
  bestFitness: number;
  lastImproved: number;
}

export interface NeatGenerationStats extends GenerationStats {
  readonly species: number;
  readonly threshold: number;
  readonly bestHidden: number;
  readonly bestConnections: number;
}

export interface NeatGenerationResult {
  readonly stats: NeatGenerationStats;
  readonly ranked: readonly NeatIndividual[];
}

export class NeatPopulation {
  readonly runSeed: number;
  readonly config: SimConfig;
  readonly neat: NeatConfig;
  generation = 0;
  individuals: NeatIndividual[];
  threshold: number;
  private species: Species[] = [];
  private nextSpeciesId = 0;
  private readonly tracker: InnovationTracker;
  private readonly rng: Rng;

  constructor(runSeed: number, config: SimConfig = DEFAULT_SIM_CONFIG, neat: NeatConfig = NEAT) {
    this.runSeed = runSeed;
    this.config = config;
    this.neat = neat;
    this.threshold = neat.COMPAT_THRESHOLD;
    this.rng = new Rng(deriveSeed(runSeed, 'neat'));
    const inputs = brainInputLabels(config).length;
    this.tracker = new InnovationTracker(inputs, ACTIONS.length);
    this.individuals = Array.from({ length: config.evolution.POPULATION }, () => ({
      genome: minimalGenome(inputs, ACTIONS.length, this.tracker, this.rng),
      fitness: 0,
      evaluation: null,
      species: -1,
    }));
  }

  step(): NeatGenerationResult {
    const result = this.evaluate();
    this.reproduce();
    return result;
  }

  evaluate(): NeatGenerationResult {
    const maps = mapsFor(this.runSeed, this.generation, this.config);
    const evaluations = evaluatePopulation(
      (i) => new NeatBrain(this.individuals[i]!.genome, this.config),
      this.individuals.length,
      maps,
      this.config,
      deriveSeed(this.runSeed, 'groups', this.generation),
    );
    this.individuals.forEach((ind, i) => {
      ind.evaluation = evaluations[i]!;
      ind.fitness = ind.evaluation.fitness;
    });
    this.speciate();

    const ranked = [...this.individuals].sort((a, b) => b.fitness - a.fitness);
    const fitness = ranked.map((r) => r.fitness);
    const goldOf = (ind: NeatIndividual): number => mean(ind.evaluation!.perMap.map((m) => m.gold));
    const best = ranked[0]!;
    const size = genomeSize(best.genome);
    const stats: NeatGenerationStats = {
      generation: this.generation,
      max: fitness[0] ?? 0,
      mean: mean(fitness),
      median: median(fitness),
      min: fitness.at(-1) ?? 0,
      bestGold: goldOf(best),
      meanGold: mean(ranked.map(goldOf)),
      bestExplored: mean(best.evaluation!.perMap.map((m) => m.explored)),
      mapSeeds: mapSeedsFor(this.runSeed, this.generation, this.config.evolution.EVAL_MAPS),
      species: this.species.length,
      threshold: this.threshold,
      bestHidden: size.hidden,
      bestConnections: size.connections,
    };
    return { stats, ranked };
  }

  /** Assegna ogni individuo alla prima specie compatibile (o a una nuova) e adatta la soglia. */
  private speciate(): void {
    for (const s of this.species) {
      s.members = [];
    }
    for (const ind of this.individuals) {
      let home = this.species.find((s) => compatibility(ind.genome, s.representative, this.neat) < this.threshold);
      if (!home) {
        home = { id: this.nextSpeciesId++, representative: ind.genome, members: [], bestFitness: -Infinity, lastImproved: this.generation };
        this.species.push(home);
      }
      home.members.push(ind);
      ind.species = home.id;
    }
    this.species = this.species.filter((s) => s.members.length > 0);
    for (const s of this.species) {
      const best = Math.max(...s.members.map((m) => m.fitness));
      if (best > s.bestFitness) {
        s.bestFitness = best;
        s.lastImproved = this.generation;
      }
    }
    // troppe specie → soglia più alta; troppo poche → più bassa
    const step = this.neat.THRESHOLD_STEP;
    if (this.species.length > this.neat.TARGET_SPECIES) {
      this.threshold += step;
    } else if (this.species.length < this.neat.TARGET_SPECIES) {
      this.threshold = Math.max(this.neat.THRESHOLD_MIN, this.threshold - step);
    }
  }

  private reproduce(): void {
    const { POPULATION } = this.config.evolution;
    const minFitness = Math.min(...this.individuals.map((i) => i.fitness));
    const globalBest = this.individuals.reduce((a, b) => (b.fitness > a.fitness ? b : a));

    // le specie ferme da troppo tempo non si riproducono (tranne le 2 migliori)
    const byBest = [...this.species].sort((a, b) => b.bestFitness - a.bestFitness);
    const alive = byBest.filter((s, rank) => rank < 2 || this.generation - s.lastImproved <= this.neat.STAGNATION);

    // fitness condivisa: media della fitness (resa positiva) dei membri
    const scores = alive.map((s) => mean(s.members.map((m) => m.fitness - minFitness + 1e-3)));
    const total = scores.reduce((a, b) => a + b, 0);
    const slots = POPULATION - 1; // un posto per il migliore assoluto, intatto
    const raw = scores.map((score) => (score / total) * slots);
    const counts = raw.map(Math.floor);
    let left = slots - counts.reduce((a, b) => a + b, 0);
    const byRemainder = raw.map((r, i) => ({ i, frac: r - Math.floor(r) })).sort((a, b) => b.frac - a.frac);
    for (let k = 0; left > 0; k += 1, left -= 1) {
      counts[byRemainder[k % byRemainder.length]!.i]! += 1;
    }

    const next: NeatIndividual[] = [{ genome: cloneGenome(globalBest.genome), fitness: 0, evaluation: null, species: -1 }];
    alive.forEach((s, si) => {
      const members = [...s.members].sort((a, b) => b.fitness - a.fitness);
      let count = counts[si]!;
      if (count > 0 && members.length >= 5) {
        next.push({ genome: cloneGenome(members[0]!.genome), fitness: 0, evaluation: null, species: -1 });
        count -= 1;
      }
      const pool = members.slice(0, Math.max(1, Math.ceil(members.length * this.neat.SURVIVAL_RATE)));
      for (let k = 0; k < count; k += 1) {
        const a = this.rng.pick(pool);
        let child: NeatGenome;
        if (pool.length > 1 && this.rng.chance(this.neat.CROSSOVER_PROB)) {
          const b = this.rng.pick(pool);
          child = a.fitness >= b.fitness ? crossover(a.genome, b.genome, this.rng) : crossover(b.genome, a.genome, this.rng);
        } else {
          child = cloneGenome(a.genome);
        }
        mutate(child, this.tracker, this.rng, this.neat);
        next.push({ genome: child, fitness: 0, evaluation: null, species: -1 });
      }
      s.representative = members[0]!.genome;
    });
    this.species = alive;
    this.individuals = next;
    this.generation += 1;
  }
}

function mean(values: readonly number[]): number {
  return values.length === 0 ? 0 : values.reduce((a, b) => a + b, 0) / values.length;
}

function median(descending: readonly number[]): number {
  const a = [...descending].sort((x, y) => x - y);
  const mid = Math.floor(a.length / 2);
  return a.length === 0 ? 0 : a.length % 2 ? a[mid]! : (a[mid - 1]! + a[mid]!) / 2;
}
