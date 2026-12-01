/**
 * Tutti i parametri del progetto in un unico posto (DESIGN.md §5.4).
 *
 * Ogni gruppo ha un'interfaccia: il codice riceve la configurazione come
 * parametro, così test ed esperimenti possono cambiarla senza toccare le
 * costanti. Uno *scenario* è una configurazione completa con un nome:
 *   - classic: le regole delle fasi 0–3 (il campione alpha gioca qui)
 *   - deep:    le complicazioni della fase 4 (acqua, crolli, altri nani, memoria)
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
  readonly DIG_COST: {
    readonly DIRT: number;
    readonly ROCK: number;
    readonly GOLD: number;
    readonly UNSTABLE: number;
  };
  readonly MAX_TICKS: number;
  /** Energia extra per entrare (o restare) in una cella d'acqua. */
  readonly WATER_COST: number;
  /** Tick consecutivi in acqua oltre i quali il nano annega. */
  readonly DROWN_TICKS: number;
  /** Tick tra lo scavo di una roccia instabile e il crollo. */
  readonly COLLAPSE_DELAY: number;
  /** Raggio (Chebyshev) del crollo: le celle vuote diventano detriti, chi c'è dentro muore. */
  readonly COLLAPSE_RADIUS: number;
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
  /** Frazione delle celle interne coperte da pozze d'acqua (0 = niente acqua). */
  readonly WATER_FRACTION: number;
  /** Frazione delle celle solide che diventano roccia instabile. */
  readonly UNSTABLE_FRACTION: number;
  /** Probabilità che una cella solida accanto all'oro sia instabile (rischio vicino al premio). */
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
// Cervello (DESIGN.md §4)
// ---------------------------------------------------------------------------

/**
 * Memoria del nano (fase 4): cosa del tick precedente rientra come input.
 *   none   → nessuna memoria (rete puramente reattiva)
 *   action → l'azione scelta al tick precedente (one-hot, 5 input)
 *   hidden → le attivazioni dello strato nascosto al tick precedente (rete di Elman)
 */
export type MemoryMode = 'none' | 'action' | 'hidden';

/**
 * Cosa vede il nano attorno a sé (fase 5, domande aperte di §9):
 *   grid3 → le 8 celle vicine (vista 3×3), one-hot per cella
 *   grid5 → le 24 celle della vista 5×5, one-hot per cella
 *   rays  → 8 raggi (le direzioni dei vicini): per ogni raggio quanto spazio
 *           libero c'è e quanto è vicina la prima cella di ogni categoria
 */
export type ViewMode = 'grid3' | 'grid5' | 'rays';

export interface SensorConfig {
  readonly VIEW: ViewMode;
  /** Lunghezza dei raggi nella vista `rays`. */
  readonly RAY_LENGTH: number;
  /** Raggio (distanza di Chebyshev) entro cui il nano "sente" l'oro. */
  readonly GOLD_SENSE_RADIUS: number;
  /** Categorie e input per acqua e crolli (fase 4). */
  readonly HAZARDS: boolean;
  /** Direzione del fungo più vicino entro GOLD_SENSE_RADIUS (fase 4: per gestire l'energia). */
  readonly FOOD_SENSE: boolean;
  /** Raggio entro cui il nano conta gli altri nani (0 = input assente). */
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

/** Azioni possibili: l'indice è quello dell'output della rete. */
export const ACTIONS = ['UP', 'DOWN', 'LEFT', 'RIGHT', 'IDLE'] as const;
export type Action = (typeof ACTIONS)[number];

export const HIDDEN_SIZE = 12;

/** 8 vicini × 4 categorie one-hot + energia + (dx, dy) dell'oro: lo scenario classico. */
export const INPUT_SIZE = 8 * 4 + 1 + 2;

/** Cervello dello scenario classico: input → hidden (tanh) → output (lineare, argmax). */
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
  /** Nani nella stessa miniera durante la valutazione (1 = ognuno da solo). */
  readonly COMPETITORS: number;
  readonly CROSSOVER: 'uniform' | 'onePoint';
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
  COMPETITORS: 1,
  CROSSOVER: 'uniform',
};

/** Pesi della fitness (DESIGN.md §5.3). */
export interface FitnessConfig {
  readonly GOLD_WEIGHT: number;
  readonly EXPLORE_WEIGHT: number;
  readonly IDLE_PENALTY: number;
  /**
   * Premio per ogni tick vissuto. Provato in fase 4 (0.02 e 0.05): allunga la
   * vita ma non aumenta l'oro raccolto, quindi resta a 0.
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
// Scenari
// ---------------------------------------------------------------------------

export type ScenarioId = 'classic' | 'deep';

/** Configurazione completa di una simulazione: quello che serve al Worker e agli script. */
export interface SimConfig {
  readonly scenario: ScenarioId;
  readonly world: WorldConfig;
  readonly map: MapConfig;
  readonly sensors: SensorConfig;
  readonly hidden: number;
  readonly evolution: EvolutionConfig;
  readonly fitness: FitnessConfig;
}

/** Fasi 0–3: miniera con terra, roccia, oro e funghi; ogni nano da solo, senza memoria. */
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
 * Fase 4: pozze d'acqua (si annega), roccia instabile che crolla (spesso
 * accanto all'oro), il conteggio degli altri nani e la memoria. I valori di
 * MEMORY e COMPETITORS vengono dagli esperimenti descritti in DESIGN.md §8.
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
    name: 'Classico',
    description: 'terra, roccia, oro e funghi; ogni nano da solo',
    config: CLASSIC_CONFIG,
  },
  deep: {
    name: 'Profondo',
    description: 'acqua, crolli, altri nani e memoria',
    config: DEEP_CONFIG,
  },
};

export const DEFAULT_SIM_CONFIG = CLASSIC_CONFIG;

export function scenarioConfig(id: ScenarioId): SimConfig {
  return SCENARIOS[id].config;
}
