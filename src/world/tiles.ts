/**
 * Mine cell types (DESIGN.md §3.2).
 *
 * Cells are small numbers (they live in a `Uint8Array`); `Tile` gives them a name.
 * WATER and UNSTABLE arrive with phase 4 and only appear in the scenarios that
 * generate them; LADDER and GAS with the infinite mine (phase 6, DESIGN.md §11.4).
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
  /** The ladder to the next level: whoever reaches it has cleared the level. */
  LADDER: 8,
  /** Gas: looks empty, but drains energy on every tick spent inside it. */
  GAS: 9,
} as const;

export type Tile = (typeof Tile)[keyof typeof Tile];

export const TILE_NAMES: Readonly<Record<Tile, string>> = {
  [Tile.EMPTY]: 'empty',
  [Tile.DIRT]: 'dirt',
  [Tile.ROCK]: 'rock',
  [Tile.BEDROCK]: 'bedrock',
  [Tile.GOLD]: 'gold',
  [Tile.MUSHROOM]: 'mushroom',
  [Tile.WATER]: 'water',
  [Tile.UNSTABLE]: 'unstable rock',
  [Tile.LADDER]: 'ladder',
  [Tile.GAS]: 'gas',
};

/** The dwarf can walk straight into it. */
export function isPassable(tile: Tile): boolean {
  return tile === Tile.EMPTY || tile === Tile.MUSHROOM || tile === Tile.WATER || tile === Tile.LADDER || tile === Tile.GAS;
}

/** The dwarf can dig it (it stays in place and the cell becomes empty). */
export function isDiggable(tile: Tile): boolean {
  return tile === Tile.DIRT || tile === Tile.ROCK || tile === Tile.GOLD || tile === Tile.UNSTABLE;
}

/** Extra energy to dig the cell (0 for cells that cannot be dug). */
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
 * Categories seen by the sensors (one-hot, DESIGN.md §4.1). Bedrock has no
 * category: for the dwarf it is the all-zeros vector, "no way through here".
 * With hazards on (phase 4) water and unstable rock get their own category;
 * without them, water looks empty and unstable rock looks like dirt.
 */
export function senseCategories(hazards: boolean): readonly string[] {
  return hazards ? ['empty', 'dig', 'gold', 'food', 'water', 'unstable'] : ['empty', 'dig', 'gold', 'food'];
}

/** Index of the cell's sense category, or -1 for bedrock. */
export function senseCategory(tile: Tile, hazards = false): number {
  switch (tile) {
    case Tile.EMPTY:
    case Tile.LADDER: // never appears in the lab scenarios
    case Tile.GAS:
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
