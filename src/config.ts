/**
 * Tutti i parametri del progetto in un unico posto (DESIGN.md §5.4).
 *
 * Ogni gruppo ha un'interfaccia: il codice riceve la configurazione come
 * parametro (con questi valori come default), così test ed esperimenti
 * possono cambiarla senza toccare le costanti.
 */

import type { NetworkShape } from './nn/network.ts';

// ---------------------------------------------------------------------------
// Mondo (DESIGN.md §3)
// ---------------------------------------------------------------------------

export interface WorldConfig {
  readonly WIDTH: number;
  readonly HEIGHT: number;
  readonly START_ENERGY: number;
  /** Energia consumata a ogni tick, qualunque cosa faccia il nano. */
  readonly TICK_COST: number;
  readonly MUSHROOM_ENERGY: number;
  /** Energia extra per scavare una cella. */
  readonly DIG_COST: { readonly DIRT: number; readonly ROCK: number; readonly GOLD: number };
  readonly MAX_TICKS: number;
}

export const WORLD: WorldConfig = {
  WIDTH: 40,
  HEIGHT: 30,
  START_ENERGY: 100,
  TICK_COST: 0.5,
  MUSHROOM_ENERGY: 30,
  DIG_COST: { DIRT: 2, ROCK: 6, GOLD: 3 },
  MAX_TICKS: 500,
};

/** Generazione procedurale della mappa (DESIGN.md §3.4). */
export interface MapConfig {
  /** Scala del value noise: più piccola = gallerie e zone di roccia più grandi. */
  readonly NOISE_SCALE: number;
  readonly NOISE_OCTAVES: number;
  /** Frazione delle celle interne che diventano gallerie vuote (noise più basso). */
  readonly EMPTY_FRACTION: number;
  /** Frazione delle celle interne che diventano roccia (noise più alto). Il resto è terra. */
  readonly ROCK_FRACTION: number;
  /** Oro e funghi: frazione delle celle interne, con un minimo garantito. */
  readonly GOLD_DENSITY: number;
  readonly MIN_GOLD: number;
  readonly MUSHROOM_DENSITY: number;
  readonly MIN_MUSHROOMS: number;
  /** Lato della caverna vuota di partenza, al centro della mappa. */
  readonly START_CAVE: number;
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
};

// ---------------------------------------------------------------------------
// Cervello (DESIGN.md §4)
// ---------------------------------------------------------------------------

export interface SensorConfig {
  /** Raggio (distanza di Chebyshev) entro cui il nano "sente" l'oro. */
  readonly GOLD_SENSE_RADIUS: number;
}

export const SENSORS: SensorConfig = {
  GOLD_SENSE_RADIUS: 8,
};

/** 8 vicini × 4 categorie one-hot + energia + (dx, dy) dell'oro. */
export const INPUT_SIZE = 8 * 4 + 1 + 2;

/** Azioni possibili: l'indice è quello dell'output della rete. */
export const ACTIONS = ['UP', 'DOWN', 'LEFT', 'RIGHT', 'IDLE'] as const;
export type Action = (typeof ACTIONS)[number];

export const HIDDEN_SIZE = 12;

/** Cervello del nano: input → hidden (tanh) → output (lineare, argmax). */
export const BRAIN_SHAPE: NetworkShape = {
  sizes: [INPUT_SIZE, HIDDEN_SIZE, ACTIONS.length],
  activations: ['tanh', 'linear'],
};

// ---------------------------------------------------------------------------
// Neuroevoluzione (DESIGN.md §5)
// ---------------------------------------------------------------------------

export interface EvolutionConfig {
  readonly POPULATION: number;
  readonly ELITE: number;
  readonly TOURNAMENT_K: number;
  readonly MUT_RATE: number;
  readonly MUT_SIGMA: number;
  /** Mappe su cui si valuta ogni individuo: la fitness è la media. */
  readonly EVAL_MAPS: number;
}

export const EVOLUTION: EvolutionConfig = {
  POPULATION: 100,
  ELITE: 5,
  TOURNAMENT_K: 4,
  // Tarati in fase 2 (300 generazioni, seed 1-3): rispetto a 0.1 / 0.3 / 2 mappe
  // il campione raccoglie più oro su mappe nuove e va verso l'oro più spesso.
  MUT_RATE: 0.05,
  MUT_SIGMA: 0.2,
  EVAL_MAPS: 4,
};

/** Pesi della fitness (DESIGN.md §5.3). */
export interface FitnessConfig {
  readonly GOLD_WEIGHT: number;
  readonly EXPLORE_WEIGHT: number;
  readonly IDLE_PENALTY: number;
}

export const FITNESS: FitnessConfig = {
  GOLD_WEIGHT: 10,
  EXPLORE_WEIGHT: 0.1,
  IDLE_PENALTY: 0.05,
};

/** Configurazione completa di una simulazione: quello che serve al Worker e agli script. */
export interface SimConfig {
  readonly world: WorldConfig;
  readonly map: MapConfig;
  readonly sensors: SensorConfig;
  readonly evolution: EvolutionConfig;
  readonly fitness: FitnessConfig;
  readonly brain: NetworkShape;
}

export const DEFAULT_SIM_CONFIG: SimConfig = {
  world: WORLD,
  map: MAP,
  sensors: SENSORS,
  evolution: EVOLUTION,
  fitness: FITNESS,
  brain: BRAIN_SHAPE,
};
