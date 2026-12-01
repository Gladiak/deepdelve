/**
 * Fitness: how "good" a dwarf is in a match (DESIGN.md §5.3).
 *
 *   fitness = GOLD_WEIGHT · gold + EXPLORE_WEIGHT · unique_cells_visited - IDLE_PENALTY · idle_ticks
 *
 * Countermeasures against reward hacking:
 *   - standing still to save energy → penalty for every idle tick
 *   - oscillating back and forth → only *unique* cells count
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
