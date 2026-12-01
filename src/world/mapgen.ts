/**
 * Procedural mine generation (DESIGN.md §3.4).
 *
 * Same seed → same map. Every generation of the evolution uses new maps, so
 * the dwarves learn to dig rather than to memorize a path.
 *
 * Steps:
 *   1. bedrock border
 *   2. value noise on every interior cell; the cells are sorted by value and
 *      split by quantiles: the lowest become empty tunnels, the highest rock,
 *      the rest dirt. That way the composition is always the same
 *      (e.g. 30% empty) even though the noise changes from seed to seed
 *   3. empty starting cave in the center
 *   4. gold scattered in the solid cells, mushrooms in the tunnels
 *   (phase 4, only when configured) water pools before the gold, unstable
 *   rock at the end, much of it next to the gold
 */

import { MAP, WORLD, type MapConfig, type WorldConfig } from '../config.ts';
import { deriveSeed, Rng } from '../rng.ts';
import { createGrid, getTile, setTile, type Grid, type Point } from './grid.ts';
import { fractalNoise } from './noise.ts';
import { Tile } from './tiles.ts';

export interface GeneratedMap {
  readonly seed: number;
  readonly grid: Grid;
  readonly start: Point;
}

/**
 * `startAt` moves the starting cave (default: the center). The infinite mine
 * starts at the top, because the ladder is further down.
 */
export function generateMap(seed: number, world: WorldConfig = WORLD, map: MapConfig = MAP, startAt?: Point): GeneratedMap {
  const rng = new Rng(seed);
  const { WIDTH: width, HEIGHT: height } = world;
  const grid = createGrid(width, height, Tile.BEDROCK);
  const start: Point = startAt ?? { x: Math.floor(width / 2), y: Math.floor(height / 2) };

  // 1-2. interior: noise → empty / dirt / rock by quantiles
  const noiseSeed = rng.int(0, 0x7fffffff);
  const interior: Array<{ x: number; y: number; n: number }> = [];
  for (let y = 1; y < height - 1; y += 1) {
    for (let x = 1; x < width - 1; x += 1) {
      const n = fractalNoise(x * map.NOISE_SCALE, y * map.NOISE_SCALE, noiseSeed, map.NOISE_OCTAVES);
      interior.push({ x, y, n });
    }
  }
  const sorted = [...interior].sort((a, b) => a.n - b.n);
  const emptyCount = Math.round(sorted.length * map.EMPTY_FRACTION);
  const rockCount = Math.round(sorted.length * map.ROCK_FRACTION);
  sorted.forEach((cell, rank) => {
    let tile: Tile = Tile.DIRT;
    if (rank < emptyCount) {
      tile = Tile.EMPTY;
    } else if (rank >= sorted.length - rockCount) {
      tile = Tile.ROCK;
    }
    setTile(grid, cell.x, cell.y, tile);
  });

  // 3. starting cave
  const half = Math.floor(map.START_CAVE / 2);
  const inCave = (x: number, y: number): boolean =>
    Math.abs(x - start.x) <= half && Math.abs(y - start.y) <= half;
  for (let dy = -half; dy <= half; dy += 1) {
    for (let dx = -half; dx <= half; dx += 1) {
      setTile(grid, start.x + dx, start.y + dy, Tile.EMPTY);
    }
  }

  // 3b. water pools (phase 4): a second noise field, the lowest cells become water.
  // Uses derived seeds rather than `rng`, so the Classic scenario's maps stay identical.
  if (map.WATER_FRACTION > 0) {
    const waterSeed = deriveSeed(seed, 'water') & 0x7fffffff;
    const candidates = interior
      .filter(({ x, y }) => !inCave(x, y))
      .map(({ x, y }) => ({ x, y, n: fractalNoise(x * map.NOISE_SCALE * 1.4, y * map.NOISE_SCALE * 1.4, waterSeed, 2) }))
      .sort((a, b) => a.n - b.n);
    const waterCount = Math.round(interior.length * map.WATER_FRACTION);
    for (const cell of candidates.slice(0, waterCount)) {
      setTile(grid, cell.x, cell.y, Tile.WATER);
    }
  }

  // 4. gold in the solid cells (outside the cave)
  const goldTarget = Math.max(map.MIN_GOLD, Math.round(interior.length * map.GOLD_DENSITY));
  const solid = interior.filter(({ x, y }) => {
    const t = getTile(grid, x, y);
    return (t === Tile.DIRT || t === Tile.ROCK) && !inCave(x, y);
  });
  for (const cell of rng.shuffle(solid).slice(0, goldTarget)) {
    setTile(grid, cell.x, cell.y, Tile.GOLD);
  }

  // 4. mushrooms in the tunnels (outside the cave); if the tunnels are not enough, in the dirt too
  const mushroomTarget = Math.max(map.MIN_MUSHROOMS, Math.round(interior.length * map.MUSHROOM_DENSITY));
  const empty = rng.shuffle(interior.filter(({ x, y }) => getTile(grid, x, y) === Tile.EMPTY && !inCave(x, y)));
  const dirt = rng.shuffle(interior.filter(({ x, y }) => getTile(grid, x, y) === Tile.DIRT && !inCave(x, y)));
  for (const cell of [...empty, ...dirt].slice(0, mushroomTarget)) {
    setTile(grid, cell.x, cell.y, Tile.MUSHROOM);
  }

  // 5. unstable rock (phase 4): often next to the gold, the risk sits near the reward
  if (map.UNSTABLE_FRACTION > 0 || map.UNSTABLE_NEAR_GOLD > 0) {
    const hazardRng = new Rng(deriveSeed(seed, 'unstable'));
    const isSolid = (x: number, y: number): boolean => {
      const t = getTile(grid, x, y);
      return (t === Tile.DIRT || t === Tile.ROCK) && !inCave(x, y);
    };
    for (const { x, y } of interior) {
      if (getTile(grid, x, y) !== Tile.GOLD) {
        continue;
      }
      for (const [dx, dy] of [[0, -1], [1, 0], [0, 1], [-1, 0]] as const) {
        if (isSolid(x + dx, y + dy) && hazardRng.chance(map.UNSTABLE_NEAR_GOLD)) {
          setTile(grid, x + dx, y + dy, Tile.UNSTABLE);
        }
      }
    }
    const solidLeft = hazardRng.shuffle(interior.filter(({ x, y }) => isSolid(x, y)));
    for (const cell of solidLeft.slice(0, Math.round(interior.length * map.UNSTABLE_FRACTION))) {
      setTile(grid, cell.x, cell.y, Tile.UNSTABLE);
    }
  }

  return { seed, grid, start };
}
