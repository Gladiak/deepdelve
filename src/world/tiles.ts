/**
 * Tipi di cella della miniera (DESIGN.md §3.2).
 *
 * Le celle sono numeri piccoli (stanno in un `Uint8Array`); `Tile` dà loro un nome.
 * WATER e UNSTABLE arrivano con la fase 4 e compaiono solo negli scenari che
 * li generano.
 */

import type { WorldConfig } from '../config.ts';

export const Tile = {
  EMPTY: 0,
  DIRT: 1,
  ROCK: 2,
  BEDROCK: 3,
  GOLD: 4,
  MUSHROOM: 5,
  WATER: 6,
  UNSTABLE: 7,
} as const;

export type Tile = (typeof Tile)[keyof typeof Tile];

export const TILE_NAMES: Readonly<Record<Tile, string>> = {
  [Tile.EMPTY]: 'vuoto',
  [Tile.DIRT]: 'terra',
  [Tile.ROCK]: 'roccia',
  [Tile.BEDROCK]: 'bedrock',
  [Tile.GOLD]: 'oro',
  [Tile.MUSHROOM]: 'fungo',
  [Tile.WATER]: 'acqua',
  [Tile.UNSTABLE]: 'roccia instabile',
};

/** Il nano può entrarci direttamente. */
export function isPassable(tile: Tile): boolean {
  return tile === Tile.EMPTY || tile === Tile.MUSHROOM || tile === Tile.WATER;
}

/** Il nano può scavarla (resta fermo e la cella diventa vuota). */
export function isDiggable(tile: Tile): boolean {
  return tile === Tile.DIRT || tile === Tile.ROCK || tile === Tile.GOLD || tile === Tile.UNSTABLE;
}

/** Energia extra per scavare la cella (0 per le celle non scavabili). */
export function digCost(tile: Tile, config: WorldConfig): number {
  switch (tile) {
    case Tile.DIRT:
      return config.DIG_COST.DIRT;
    case Tile.ROCK:
      return config.DIG_COST.ROCK;
    case Tile.GOLD:
      return config.DIG_COST.GOLD;
    case Tile.UNSTABLE:
      return config.DIG_COST.UNSTABLE;
    default:
      return 0;
  }
}

/**
 * Categorie viste dai sensori (one-hot, DESIGN.md §4.1). Il bedrock non ha
 * categoria: per il nano è il vettore di soli zeri, "qui non si passa".
 * Con i pericoli attivi (fase 4) acqua e roccia instabile hanno una
 * categoria propria; senza, l'acqua sembra vuoto e l'instabile terra.
 */
export function senseCategories(hazards: boolean): readonly string[] {
  return hazards ? ['vuoto', 'scav', 'oro', 'fungo', 'acqua', 'instab'] : ['vuoto', 'scav', 'oro', 'fungo'];
}

/** Indice della categoria sensoriale della cella, o -1 per il bedrock. */
export function senseCategory(tile: Tile, hazards = false): number {
  switch (tile) {
    case Tile.EMPTY:
      return 0;
    case Tile.DIRT:
    case Tile.ROCK:
      return 1;
    case Tile.GOLD:
      return 2;
    case Tile.MUSHROOM:
      return 3;
    case Tile.WATER:
      return hazards ? 4 : 0;
    case Tile.UNSTABLE:
      return hazards ? 5 : 1;
    default:
      return -1;
  }
}
