/**
 * Tipi di cella della miniera (DESIGN.md §3.2).
 *
 * Le celle sono numeri piccoli (stanno in un `Uint8Array`); `Tile` dà loro un nome.
 */

import type { WorldConfig } from '../config.ts';

export const Tile = {
  EMPTY: 0,
  DIRT: 1,
  ROCK: 2,
  BEDROCK: 3,
  GOLD: 4,
  MUSHROOM: 5,
} as const;

export type Tile = (typeof Tile)[keyof typeof Tile];

export const TILE_NAMES: Readonly<Record<Tile, string>> = {
  [Tile.EMPTY]: 'vuoto',
  [Tile.DIRT]: 'terra',
  [Tile.ROCK]: 'roccia',
  [Tile.BEDROCK]: 'bedrock',
  [Tile.GOLD]: 'oro',
  [Tile.MUSHROOM]: 'fungo',
};

/** Il nano può entrarci direttamente. */
export function isPassable(tile: Tile): boolean {
  return tile === Tile.EMPTY || tile === Tile.MUSHROOM;
}

/** Il nano può scavarla (resta fermo e la cella diventa vuota). */
export function isDiggable(tile: Tile): boolean {
  return tile === Tile.DIRT || tile === Tile.ROCK || tile === Tile.GOLD;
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
    default:
      return 0;
  }
}

/**
 * Categorie viste dai sensori (one-hot, DESIGN.md §4.1). Il bedrock non ha
 * categoria: per il nano è il vettore di soli zeri, "qui non si passa".
 */
export const SENSE_CATEGORIES = ['vuoto', 'scav', 'oro', 'fungo'] as const;

/** Indice della categoria sensoriale della cella, o -1 per il bedrock. */
export function senseCategory(tile: Tile): number {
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
    default:
      return -1;
  }
}
