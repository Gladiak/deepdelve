import { createGrid, setTile } from '../src/world/grid.ts';
import type { GeneratedMap } from '../src/world/mapgen.ts';
import { Tile } from '../src/world/tiles.ts';

const SYMBOLS: Record<string, Tile> = {
  '.': Tile.EMPTY,
  d: Tile.DIRT,
  r: Tile.ROCK,
  '#': Tile.BEDROCK,
  g: Tile.GOLD,
  m: Tile.MUSHROOM,
  '@': Tile.EMPTY, // starting position
  '~': Tile.WATER,
  u: Tile.UNSTABLE,
};

/**
 * Map from an ASCII drawing, for readable tests:
 *   . empty  d dirt  r rock  # bedrock  g gold  m mushroom  @ start  ~ water  u unstable
 */
export function mapFromAscii(rows: string[], seed = 0): GeneratedMap {
  const height = rows.length;
  const width = rows[0]!.length;
  const grid = createGrid(width, height);
  let start = { x: 0, y: 0 };
  rows.forEach((row, y) => {
    [...row].forEach((ch, x) => {
      const tile = SYMBOLS[ch];
      if (tile === undefined) {
        throw new Error(`Unknown symbol '${ch}'`);
      }
      setTile(grid, x, y, tile);
      if (ch === '@') {
        start = { x, y };
      }
    });
  });
  return { seed, grid, start };
}
