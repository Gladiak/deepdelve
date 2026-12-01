/**
 * Sensors: they turn what the dwarf "sees" into a vector of numbers, the
 * input of its network (DESIGN.md §4.1).
 *
 * Classic scenario (35 inputs):
 *   [0..31]  8 neighboring cells × one-hot over 4 categories (empty, diggable, gold, food)
 *            bedrock = all zeros
 *   [32]     remaining energy / START_ENERGY, capped at 1
 *   [33..34] direction of the nearest gold within R: (dx / R, dy / R), or (0, 0)
 *
 * With FOOD_SENSE (phase 4) the direction of the nearest mushroom is added.
 * With hazards (phase 4) there are 6 categories (+ water, unstable) and
 * "in water" (ticks in water / DROWN_TICKS) and "danger" (1 if the dwarf is in
 * the area of an upcoming collapse) are added. With DWARF_SENSE_RADIUS > 0
 * "dwarves near" is added. Memory is not a sensor: the brain adds it.
 */

import { SENSORS, type SensorConfig, type ViewMode } from '../config.ts';
import { getTile, type Grid, type Point } from '../world/grid.ts';
import { isPassable, senseCategories, senseCategory, Tile } from '../world/tiles.ts';
import { inCollapseZone, type Dwarf, type World } from '../world/world.ts';

/** Neighbors clockwise starting from north (y grows downward). */
export const NEIGHBORS = [
  { dx: 0, dy: -1, label: 'N' },
  { dx: 1, dy: -1, label: 'NE' },
  { dx: 1, dy: 0, label: 'E' },
  { dx: 1, dy: 1, label: 'SE' },
  { dx: 0, dy: 1, label: 'S' },
  { dx: -1, dy: 1, label: 'SW' },
  { dx: -1, dy: 0, label: 'W' },
  { dx: -1, dy: -1, label: 'NW' },
] as const;

/** Cells observed in the grid views, row by row, without the center. */
export function viewOffsets(view: ViewMode): ReadonlyArray<{ dx: number; dy: number; label: string }> {
  if (view === 'grid3' || view === 'rays') {
    return NEIGHBORS;
  }
  const cells: Array<{ dx: number; dy: number; label: string }> = [];
  for (let dy = -2; dy <= 2; dy += 1) {
    for (let dx = -2; dx <= 2; dx += 1) {
      if (dx !== 0 || dy !== 0) {
        cells.push({ dx, dy, label: `${dx},${dy}` });
      }
    }
  }
  return cells;
}

/** Categories along a ray: "free" (walkable space) + the ones other than "empty". */
function rayCategories(categories: readonly string[]): string[] {
  return ['free', ...categories.filter((c) => c !== 'empty')];
}

/** Where each input sits in the vector: depends on the sensor configuration. */
export interface SensorLayout {
  readonly size: number;
  readonly labels: readonly string[];
  readonly categories: readonly string[];
  readonly energy: number;
  readonly goldDx: number;
  readonly goldDy: number;
  /** -1 if the input is absent. */
  readonly foodDx: number;
  readonly foodDy: number;
  readonly water: number;
  readonly danger: number;
  readonly dwarves: number;
}

export function sensorLayout(config: SensorConfig = SENSORS): SensorLayout {
  const categories = senseCategories(config.HAZARDS);
  const labels =
    config.VIEW === 'rays'
      ? NEIGHBORS.flatMap((n) => rayCategories(categories).map((c) => `${n.label}→${c}`))
      : viewOffsets(config.VIEW).flatMap((n) => categories.map((c) => `${n.label}:${c}`));
  const energy = labels.push('energy') - 1;
  const goldDx = labels.push('gold dx') - 1;
  const goldDy = labels.push('gold dy') - 1;
  const foodDx = config.FOOD_SENSE ? labels.push('food dx') - 1 : -1;
  const foodDy = config.FOOD_SENSE ? labels.push('food dy') - 1 : -1;
  const water = config.HAZARDS ? labels.push('in water') - 1 : -1;
  const danger = config.HAZARDS ? labels.push('danger') - 1 : -1;
  const dwarves = config.DWARF_SENSE_RADIUS > 0 ? labels.push('dwarves near') - 1 : -1;
  return { size: labels.length, labels, categories, energy, goldDx, goldDy, foodDx, foodDy, water, danger, dwarves };
}

const layoutCache = new WeakMap<SensorConfig, SensorLayout>();

function cachedLayout(config: SensorConfig): SensorLayout {
  let layout = layoutCache.get(config);
  if (!layout) {
    layout = sensorLayout(config);
    layoutCache.set(config, layout);
  }
  return layout;
}

/** Labels of the Classic scenario (35 inputs). */
export const INPUT_LABELS: readonly string[] = sensorLayout(SENSORS).labels;
export const ENERGY_INPUT = sensorLayout(SENSORS).energy;
export const GOLD_DX_INPUT = sensorLayout(SENSORS).goldDx;
export const GOLD_DY_INPUT = sensorLayout(SENSORS).goldDy;

/** Reads the dwarf's sensors and returns the input vector (without memory). */
export function readSensors(world: World, dwarf: Dwarf, config: SensorConfig = SENSORS): Float64Array {
  const layout = cachedLayout(config);
  const input = new Float64Array(layout.size);
  const perCell = layout.categories.length;

  if (config.VIEW === 'rays') {
    readRays(world.grid, dwarf, config, layout.categories, input);
  } else {
    viewOffsets(config.VIEW).forEach((n, i) => {
      const category = senseCategory(getTile(world.grid, dwarf.x + n.dx, dwarf.y + n.dy), config.HAZARDS);
      if (category >= 0) {
        input[i * perCell + category] = 1;
      }
    });
  }

  input[layout.energy] = Math.min(1, dwarf.energy / world.config.START_ENERGY);

  const radius = config.GOLD_SENSE_RADIUS;
  const gold = nearestGold(world.grid, dwarf, radius);
  if (gold) {
    input[layout.goldDx] = (gold.x - dwarf.x) / radius;
    input[layout.goldDy] = (gold.y - dwarf.y) / radius;
  }

  if (layout.foodDx >= 0) {
    const food = nearestTile(world.grid, dwarf, radius, Tile.MUSHROOM);
    if (food) {
      input[layout.foodDx] = (food.x - dwarf.x) / radius;
      input[layout.foodDy] = (food.y - dwarf.y) / radius;
    }
  }
  if (layout.water >= 0) {
    input[layout.water] = Math.min(1, dwarf.waterTicks / Math.max(1, world.config.DROWN_TICKS));
  }
  if (layout.danger >= 0) {
    input[layout.danger] = inCollapseZone(world, dwarf) ? 1 : 0;
  }
  if (layout.dwarves >= 0) {
    const r = config.DWARF_SENSE_RADIUS;
    let near = 0;
    for (const other of world.dwarves) {
      if (other !== dwarf && other.alive && Math.max(Math.abs(other.x - dwarf.x), Math.abs(other.y - dwarf.y)) <= r) {
        near += 1;
      }
    }
    input[layout.dwarves] = Math.min(1, near / 3);
  }
  return input;
}

/**
 * Ray view: for each of the 8 directions, up to RAY_LENGTH cells or the bedrock.
 *   free           → consecutive walkable cells from the first one, / RAY_LENGTH
 *   each category  → (R - d + 1) / R for the first cell of that category at distance d
 *                    (1 if adjacent, 0 if there is none); the ray "sees through"
 *                    rock, like the gold sense
 */
function readRays(grid: Grid, from: Point, config: SensorConfig, categories: readonly string[], out: Float64Array): void {
  const R = config.RAY_LENGTH;
  const rayCats = rayCategories(categories);
  const perRay = rayCats.length;
  NEIGHBORS.forEach((n, i) => {
    const base = i * perRay;
    let free = 0;
    let blocked = false;
    for (let d = 1; d <= R; d += 1) {
      const tile = getTile(grid, from.x + n.dx * d, from.y + n.dy * d);
      if (tile === Tile.BEDROCK) {
        break;
      }
      if (!blocked && isPassable(tile)) {
        free += 1;
      } else {
        blocked = true;
      }
      const category = senseCategory(tile, config.HAZARDS);
      const name = categories[category];
      const slot = name === undefined || name === 'empty' ? -1 : rayCats.indexOf(name);
      if (slot > 0 && out[base + slot] === 0) {
        out[base + slot] = (R - d + 1) / R;
      }
    }
    out[base] = free / R;
  });
}

/**
 * Nearest gold within `radius` (Chebyshev distance: the square of side 2R+1
 * centered on the dwarf). The search goes by concentric rings, nearest first;
 * within the same ring the smallest Euclidean distance wins, then the scan
 * order (row by row): the result is deterministic.
 */
export function nearestGold(grid: Grid, from: Point, radius: number): Point | null {
  return nearestTile(grid, from, radius, Tile.GOLD);
}

/** Like `nearestGold`, for any cell type. */
export function nearestTile(grid: Grid, from: Point, radius: number, tile: Tile): Point | null {
  const { width, height, cells } = grid;
  for (let r = 1; r <= radius; r += 1) {
    let best: Point | null = null;
    let bestDist = Infinity;
    for (let dy = -r; dy <= r; dy += 1) {
      const y = from.y + dy;
      // only the edge of ring r: the whole top and bottom rows, the two ends of
      // the rows in between (visiting the inside too made the search O(R³))
      const step = dy === -r || dy === r ? 1 : 2 * r;
      for (let dx = -r; dx <= r; dx += step) {
        const x = from.x + dx;
        // read inline (outside the grid is bedrock, as in getTile): this runs for every dwarf at every tick
        const cell = x >= 0 && y >= 0 && x < width && y < height ? cells[y * width + x] : Tile.BEDROCK;
        if (cell === tile) {
          const dist = dx * dx + dy * dy;
          if (dist < bestDist) {
            bestDist = dist;
            best = { x, y };
          }
        }
      }
    }
    if (best) {
      return best;
    }
  }
  return null;
}
