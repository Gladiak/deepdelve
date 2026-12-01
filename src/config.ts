/**
 * All the project's parameters in one place (DESIGN.md §5.4).
 *
 * Every group has an interface: code receives the configuration as a
 * parameter, so tests and experiments can change it without touching the
 * constants. A *scenario* is a complete configuration with a name:
 *   - classic: the rules of phases 0–3 (the alpha champion plays here)
 *   - deep:    the phase 4 complications (water, collapses, other dwarves, memory)
 */

import type { NetworkShape } from './nn/network.ts';

// ---------------------------------------------------------------------------
// World (DESIGN.md §3)
// ---------------------------------------------------------------------------

export interface WorldConfig {
  readonly WIDTH: number;
  readonly HEIGHT: number;
  readonly START_ENERGY: number;
  /** Energy spent every tick, whatever the dwarf does. */
  readonly TICK_COST: number;
  readonly MUSHROOM_ENERGY: number;
  /** Extra energy to dig a cell. */
  readonly DIG_COST: {
    readonly DIRT: number;
    readonly ROCK: number;
    readonly GOLD: number;
    readonly UNSTABLE: number;
  };
  readonly MAX_TICKS: number;
  /** Extra energy to enter (or stay in) a water cell. */
  readonly WATER_COST: number;
  /** Consecutive ticks in water after which the dwarf drowns. */
  readonly DROWN_TICKS: number;
  /** Ticks between digging an unstable rock and the collapse. */
  readonly COLLAPSE_DELAY: number;
  /** Collapse radius (Chebyshev): empty cells become rubble, whoever is inside dies. */
  readonly COLLAPSE_RADIUS: number;
  /** Extra energy for every tick spent in gas (phase 6). */
  readonly GAS_COST: number;
}

export const WORLD: WorldConfig = {
  WIDTH: 40,
  HEIGHT: 30,
  START_ENERGY: 100,
  TICK_COST: 0.5,
  MUSHROOM_ENERGY: 30,
  DIG_COST: { DIRT: 2, ROCK: 6, GOLD: 3, UNSTABLE: 2 },
  MAX_TICKS: 500,
  WATER_COST: 1,
  DROWN_TICKS: 4,
  COLLAPSE_DELAY: 3,
  COLLAPSE_RADIUS: 1,
  GAS_COST: 3,
};

/** Procedural map generation (DESIGN.md §3.4). */
export interface MapConfig {
  /** Value noise scale: smaller = larger tunnels and rock areas. */
  readonly NOISE_SCALE: number;
  readonly NOISE_OCTAVES: number;
  /** Fraction of interior cells that become empty tunnels (lowest noise). */
  readonly EMPTY_FRACTION: number;
  /** Fraction of interior cells that become rock (highest noise). The rest is dirt. */
  readonly ROCK_FRACTION: number;
  /** Gold and mushrooms: fraction of interior cells, with a guaranteed minimum. */
  readonly GOLD_DENSITY: number;
  readonly MIN_GOLD: number;
  readonly MUSHROOM_DENSITY: number;
  readonly MIN_MUSHROOMS: number;
  /** Side of the empty starting cave, in the middle of the map. */
  readonly START_CAVE: number;
  /** Fraction of interior cells covered by water pools (0 = no water). */
  readonly WATER_FRACTION: number;
  /** Fraction of solid cells that become unstable rock. */
  readonly UNSTABLE_FRACTION: number;
  /** Probability that a solid cell next to gold is unstable (risk near the reward). */
  readonly UNSTABLE_NEAR_GOLD: number;
}

export const MAP: MapConfig = {
  NOISE_SCALE: 0.16,
  NOISE_OCTAVES: 3,
  EMPTY_FRACTION: 0.3,
  ROCK_FRACTION: 0.25,
  GOLD_DENSITY: 0.03,
  MIN_GOLD: 10,
  MUSHROOM_DENSITY: 0.02,
  MIN_MUSHROOMS: 6,
  START_CAVE: 3,
  WATER_FRACTION: 0,
  UNSTABLE_FRACTION: 0,
  UNSTABLE_NEAR_GOLD: 0,
};

// ---------------------------------------------------------------------------
// Brain (DESIGN.md §4)
// ---------------------------------------------------------------------------

/**
 * The dwarf's memory (phase 4): what from the previous tick comes back as input.
 *   none   → no memory (purely reactive network)
 *   action → the action chosen on the previous tick (one-hot, 5 inputs)
 *   hidden → the hidden layer's activations on the previous tick (Elman network)
 */
export type MemoryMode = 'none' | 'action' | 'hidden';

/**
 * What the dwarf sees around itself (phase 5, open questions of §9):
 *   grid3 → the 8 neighboring cells (3×3 view), one-hot per cell
 *   grid5 → the 24 cells of the 5×5 view, one-hot per cell
 *   rays  → 8 rays (the neighbor directions): for each ray how much free
 *           space there is and how close the first cell of each category is
 */
export type ViewMode = 'grid3' | 'grid5' | 'rays';

export interface SensorConfig {
  readonly VIEW: ViewMode;
  /** Length of the rays in the `rays` view. */
  readonly RAY_LENGTH: number;
  /** Radius (Chebyshev distance) within which the dwarf "smells" gold. */
  readonly GOLD_SENSE_RADIUS: number;
  /** Categories and inputs for water and collapses (phase 4). */
  readonly HAZARDS: boolean;
  /** Direction of the nearest mushroom within GOLD_SENSE_RADIUS (phase 4: to manage energy). */
  readonly FOOD_SENSE: boolean;
  /** Radius within which the dwarf counts the other dwarves (0 = no such input). */
  readonly DWARF_SENSE_RADIUS: number;
  readonly MEMORY: MemoryMode;
}

export const SENSORS: SensorConfig = {
  VIEW: 'grid3',
  RAY_LENGTH: 8,
  GOLD_SENSE_RADIUS: 8,
  HAZARDS: false,
  FOOD_SENSE: false,
  DWARF_SENSE_RADIUS: 0,
  MEMORY: 'none',
};

/** Possible actions: the index is the network output's index. */
export const ACTIONS = ['UP', 'DOWN', 'LEFT', 'RIGHT', 'IDLE'] as const;
export type Action = (typeof ACTIONS)[number];

export const HIDDEN_SIZE = 12;

/** 8 neighbors × 4 one-hot categories + energy + gold (dx, dy): the Classic scenario. */
export const INPUT_SIZE = 8 * 4 + 1 + 2;

/** Classic scenario brain: input → hidden (tanh) → output (linear, argmax). */
export const BRAIN_SHAPE: NetworkShape = {
  sizes: [INPUT_SIZE, HIDDEN_SIZE, ACTIONS.length],
  activations: ['tanh', 'linear'],
};

// ---------------------------------------------------------------------------
// Neuroevolution (DESIGN.md §5)
// ---------------------------------------------------------------------------

export interface EvolutionConfig {
  readonly POPULATION: number;
  readonly ELITE: number;
  readonly TOURNAMENT_K: number;
  readonly MUT_RATE: number;
  readonly MUT_SIGMA: number;
  /** Maps each individual is evaluated on: the fitness is the mean. */
  readonly EVAL_MAPS: number;
  /** Dwarves in the same mine during evaluation (1 = each on its own). */
  readonly COMPETITORS: number;
  readonly CROSSOVER: 'uniform' | 'onePoint';
}

export const EVOLUTION: EvolutionConfig = {
  POPULATION: 100,
  ELITE: 5,
  TOURNAMENT_K: 4,
  // Tuned in phase 2 (300 generations, seeds 1-3): compared to 0.1 / 0.3 / 2 maps
  // the champion collects more gold on new maps and heads toward gold more often.
  MUT_RATE: 0.05,
  MUT_SIGMA: 0.2,
  EVAL_MAPS: 4,
  COMPETITORS: 1,
  CROSSOVER: 'uniform',
};

/** Fitness weights (DESIGN.md §5.3). */
export interface FitnessConfig {
  readonly GOLD_WEIGHT: number;
  readonly EXPLORE_WEIGHT: number;
  readonly IDLE_PENALTY: number;
  /**
   * Reward for every tick lived. Tried in phase 4 (0.02 and 0.05): it makes
   * lives longer but does not increase the gold collected, so it stays at 0.
   */
  readonly SURVIVAL_WEIGHT: number;
}

export const FITNESS: FitnessConfig = {
  GOLD_WEIGHT: 10,
  EXPLORE_WEIGHT: 0.1,
  IDLE_PENALTY: 0.05,
  SURVIVAL_WEIGHT: 0,
};

// ---------------------------------------------------------------------------
// Scenarios
// ---------------------------------------------------------------------------

export type ScenarioId = 'classic' | 'deep';

/** Complete configuration of a simulation: what the Worker and the scripts need. */
export interface SimConfig {
  readonly scenario: ScenarioId;
  readonly world: WorldConfig;
  readonly map: MapConfig;
  readonly sensors: SensorConfig;
  readonly hidden: number;
  readonly evolution: EvolutionConfig;
  readonly fitness: FitnessConfig;
}

/** Phases 0–3: a mine with dirt, rock, gold and mushrooms; each dwarf on its own, no memory. */
export const CLASSIC_CONFIG: SimConfig = {
  scenario: 'classic',
  world: WORLD,
  map: MAP,
  sensors: SENSORS,
  hidden: HIDDEN_SIZE,
  evolution: EVOLUTION,
  fitness: FITNESS,
};

/**
 * Phase 4: water pools (you can drown), unstable rock that collapses (often
 * next to gold), the count of the other dwarves, and memory. The MEMORY and
 * COMPETITORS values come from the experiments described in DESIGN.md §8.
 */
export const DEEP_CONFIG: SimConfig = {
  scenario: 'deep',
  world: WORLD,
  map: { ...MAP, WATER_FRACTION: 0.06, UNSTABLE_FRACTION: 0.03, UNSTABLE_NEAR_GOLD: 0.3 },
  sensors: { ...SENSORS, HAZARDS: true, FOOD_SENSE: true, DWARF_SENSE_RADIUS: 3, MEMORY: 'action' },
  hidden: HIDDEN_SIZE,
  evolution: { ...EVOLUTION, COMPETITORS: 1 },
  fitness: FITNESS,
};

export const SCENARIOS: Readonly<Record<ScenarioId, { readonly name: string; readonly description: string; readonly config: SimConfig }>> = {
  classic: {
    name: 'Classic',
    description: 'dirt, rock, gold and mushrooms; each dwarf on its own',
    config: CLASSIC_CONFIG,
  },
  deep: {
    name: 'Deep',
    description: 'water, collapses, other dwarves and memory',
    config: DEEP_CONFIG,
  },
};

export const DEFAULT_SIM_CONFIG = CLASSIC_CONFIG;

export function scenarioConfig(id: ScenarioId): SimConfig {
  return SCENARIOS[id].config;
}
