/**
 * Fitness: quanto è "bravo" un nano in una partita (DESIGN.md §5.3).
 *
 *   fitness = GOLD_WEIGHT · oro + EXPLORE_WEIGHT · celle_uniche_visitate - IDLE_PENALTY · tick_fermo
 *
 * Contromisure al reward hacking:
 *   - stare fermi per risparmiare energia → penalità per ogni tick fermo
 *   - oscillare avanti e indietro → conta solo le celle *uniche*
 */

import { FITNESS, type FitnessConfig } from '../config.ts';

export interface EpisodeStats {
  readonly gold: number;
  readonly explored: number;
  readonly idleTicks: number;
  readonly ticksAlive: number;
  readonly digs: number;
  readonly mushrooms: number;
}

export function computeFitness(stats: EpisodeStats, config: FitnessConfig = FITNESS): number {
  return (
    config.GOLD_WEIGHT * stats.gold +
    config.EXPLORE_WEIGHT * stats.explored -
    config.IDLE_PENALTY * stats.idleTicks +
    config.SURVIVAL_WEIGHT * stats.ticksAlive
  );
}
