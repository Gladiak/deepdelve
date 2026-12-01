/**
 * Mine grid: a flat `Uint8Array` with one cell per position.
 * Cell (x, y) is at index y * width + x.
 */

import { Tile } from './tiles.ts';

export interface Grid {
  readonly width: number;
  readonly height: number;
  readonly cells: Uint8Array;
}

export interface Point {
  readonly x: number;
  readonly y: number;
}

export function createGrid(width: number, height: number, fill: Tile = Tile.EMPTY): Grid {
  return { width, height, cells: new Uint8Array(width * height).fill(fill) };
}

export function cloneGrid(grid: Grid): Grid {
  return { width: grid.width, height: grid.height, cells: grid.cells.slice() };
}

export function inBounds(grid: Grid, x: number, y: number): boolean {
  return x >= 0 && y >= 0 && x < grid.width && y < grid.height;
}

/** Outside the grid reads as bedrock: the edge of the world cannot be crossed. */
export function getTile(grid: Grid, x: number, y: number): Tile {
  if (!inBounds(grid, x, y)) {
    return Tile.BEDROCK;
  }
  return grid.cells[y * grid.width + x] as Tile;
}

export function setTile(grid: Grid, x: number, y: number, tile: Tile): void {
  if (inBounds(grid, x, y)) {
    grid.cells[y * grid.width + x] = tile;
  }
}

export function countTiles(grid: Grid, tile: Tile): number {
  let count = 0;
  for (const cell of grid.cells) {
    if (cell === tile) {
      count += 1;
    }
  }
  return count;
}
