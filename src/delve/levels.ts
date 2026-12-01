/**
 * The levels of the infinite mine (DESIGN.md §11.4).
 *
 * A level `n` (from 1) has difficulty parameters that depend only on `n`;
 * its *variants* only change the layout (the seed). Each variant is a normal
 * map (§3.4) with two additions:
 *   - the start is at the top and the **ladder** `▼` further down, at a
 *     distance that grows with the level;
 *   - from level 16, **gas**: tunnel cells that drain energy.
 *
 * Every variant is **solvable**: a minimum-cost search (Dijkstra on the
 * energy costs of the tick rules) checks that a path exists from the start
 * to the ladder within a share of the starting energy, without counting
 * mushrooms.
 *
 * From level 7 an **underground river** cuts the mine from side to side
 * between the start and the ladder: 5 cells wide, it drowns whoever swims
 * straight across (you drown after more than 4 ticks in water); you can only
 * cross at the fords, 2 cells wide. The same search, run backwards from the
 * ladder, gives for each cell how much energy is still needed to get there:
 * the fitness uses it to reward whoever gets closer (§11.5).
 */

import { MAP, WORLD, type MapConfig, type WorldConfig } from '../config.ts';
import { deriveSeed, Rng } from '../rng.ts';
import { getTile, setTile, type Grid, type Point } from '../world/grid.ts';
import { generateMap, type GeneratedMap } from '../world/mapgen.ts';
import { fractalNoise } from '../world/noise.ts';
import { isPassable, Tile } from '../world/tiles.ts';

export type Mechanic = 'water' | 'collapses' | 'dark' | 'gas';

/** Level from which each mechanic appears. */
export const MECHANIC_FROM: Readonly<Record<Mechanic, number>> = { water: 7, collapses: 10, dark: 13, gas: 16 };

export interface LevelParams {
  readonly level: number;
  readonly world: WorldConfig;
  readonly map: MapConfig;
  /** Straight-line distance between the start and the ladder. */
  readonly ladderDistance: number;
  /**
   * The largest share of the starting energy the best path to the ladder may
   * cost. It grows going down (from 50% to 85%), and the best path costs at
   * least this share minus ENERGY_WINDOW: the deeper you go, the less energy
   * you can waste (§11.4).
   */
  readonly energyBudget: number;
  /** Width of the underground river to swim across (0 = no river). */
  readonly riverWidth: number;
  /** Fraction of the tunnels that become gas. */
  readonly gasFraction: number;
  /** Radius of the distance senses (gold, mushrooms, water, gas): it shrinks in the dark. */
  readonly senseRadius: number;
  readonly mechanics: readonly Mechanic[];
}

/** Extra "fake" energy per water cell in the search for the guaranteed path. */
const WATER_PENALTY = 2;

/** The best path costs between (energyBudget − ENERGY_WINDOW) and energyBudget of the starting energy. */
export const ENERGY_WINDOW = 0.2;

/** Sense radius in the light (as in the lab, §4.1). */
export const BASE_SENSE_RADIUS = 8;

const clamp = (v: number, lo: number, hi: number): number => Math.min(hi, Math.max(lo, v));

/** Difficulty parameters of level `n` (§11.4). The values are the starting point of the tuning (§11.10). */
export function levelParams(level: number): LevelParams {
  if (!Number.isInteger(level) || level < 1) {
    throw new RangeError(`Invalid level: ${level}`);
  }
  const k = level - 1;
  const has = (m: Mechanic): boolean => level >= MECHANIC_FROM[m];
  const mechanics = (Object.keys(MECHANIC_FROM) as Mechanic[]).filter(has);
  const map: MapConfig = {
    ...MAP,
    // the deeper, the fewer tunnels and the more rock
    EMPTY_FRACTION: clamp(0.3 - 0.008 * k, 0.14, 0.3),
    ROCK_FRACTION: clamp(0.25 + 0.01 * k, 0.25, 0.45),
    // and less food
    MUSHROOM_DENSITY: 0.02 * 0.94 ** k,
    MIN_MUSHROOMS: Math.max(1, 6 - Math.floor(k / 3)),
    WATER_FRACTION: has('water') ? clamp(0.04 + 0.004 * (level - MECHANIC_FROM.water), 0, 0.1) : 0,
    UNSTABLE_FRACTION: has('collapses') ? clamp(0.015 + 0.002 * (level - MECHANIC_FROM.collapses), 0, 0.05) : 0,
    UNSTABLE_NEAR_GOLD: has('collapses') ? clamp(0.25 + 0.01 * (level - MECHANIC_FROM.collapses), 0, 0.4) : 0,
  };
  return {
    level,
    world: WORLD,
    map,
    ladderDistance: Math.min(28, 7 + 1.5 * k),
    energyBudget: Math.min(0.85, 0.5 + 0.02 * k),
    // you drown after more than DROWN_TICKS (4) ticks in water: 5 wide, crossable only at the fords
    riverWidth: has('water') ? 5 : 0,
    gasFraction: has('gas') ? clamp(0.25 + 0.02 * (level - MECHANIC_FROM.gas), 0, 0.45) : 0,
    senseRadius: has('dark') ? Math.max(3, BASE_SENSE_RADIUS - (level - MECHANIC_FROM.dark + 1)) : BASE_SENSE_RADIUS,
    mechanics,
  };
}

export type VariantKind = 'train' | 'exam';

/** Map size in cells. Training and exams always use the standard 40×30 (WORLD). */
export interface MapSize {
  readonly width: number;
  readonly height: number;
}

/** The smallest map a level fits in (start cave, river, ladder below it). */
export const MIN_MAP: MapSize = { width: 30, height: 24 };

export interface Level {
  readonly params: LevelParams;
  readonly kind: VariantKind;
  readonly variant: number;
  /** The map, with the ladder and the gas already in place. */
  readonly map: GeneratedMap;
  readonly ladder: Point;
  /** The cell that was where the ladder is (the screen shows it until the ladder has been found). */
  readonly under: Tile;
  /** Minimum energy to reach the ladder from each cell (Infinity if unreachable). */
  readonly costToLadder: Float64Array;
  /** costToLadder of the start. */
  readonly startCost: number;
}

/**
 * A variant of level `n`. Same arguments → same map. Exam variants have
 * different seeds from the training ones: the exam measures whether the clan
 * has learned, not whether it has memorized (§11.5).
 */
export function generateLevel(clanSeed: number, level: number, kind: VariantKind, variant: number, size?: MapSize): Level {
  // a different size (the stage that fills the terminal) is the same level with
  // more or less room around it: same difficulty parameters, its own layout
  const custom = size !== undefined && (size.width !== WORLD.WIDTH || size.height !== WORLD.HEIGHT);
  const base = levelParams(level);
  const params: LevelParams = custom ? { ...base, world: { ...base.world, WIDTH: size.width, HEIGHT: size.height } } : base;
  const { world } = params;
  const start: Point = { x: Math.floor(world.WIDTH / 2), y: 2 };
  const budget = world.START_ENERGY * params.energyBudget;
  const atLeast = world.START_ENERGY * (params.energyBudget - ENERGY_WINDOW);

  for (let attempt = 0; ; attempt += 1) {
    const seed = custom
      ? deriveSeed(clanSeed, 'level', level, kind, variant, attempt, 'size', size.width, size.height)
      : deriveSeed(clanSeed, 'level', level, kind, variant, attempt);
    const map = generateMap(seed, world, params.map, start);
    const rng = new Rng(deriveSeed(seed, 'ladder'));
    if (params.gasFraction > 0) {
      placeGas(map.grid, start, params.gasFraction, deriveSeed(seed, 'gas'));
    }
    const below = params.riverWidth > 0 ? placeRiver(map.grid, start, params.riverWidth, new Rng(deriveSeed(seed, 'river'))) : start.y + 3;
    const fromStart = energyField(map.grid, start, world);
    const ladder = chooseLadder(map.grid, start, fromStart, params.ladderDistance, budget, atLeast, rng, below);
    if (!ladder) {
      if (attempt >= 50) {
        throw new Error(`Level ${level}: no solvable variant after 50 attempts`);
      }
      continue;
    }
    const under = getTile(map.grid, ladder.x, ladder.y);
    setTile(map.grid, ladder.x, ladder.y, Tile.LADDER);
    const costToLadder = energyField(map.grid, ladder, world);
    return { params, kind, variant, map, ladder, under, costToLadder, startCost: costToLadder[start.y * world.WIDTH + start.x]! };
  }
}

/**
 * Energy to *enter* a cell, with the tick rules (§3.3): moving costs
 * TICK_COST; a cell to dig costs one digging tick (TICK_COST plus the dig
 * cost) and one to step in. Water has a small penalty (the guaranteed path
 * avoids it when it can); mushrooms give no energy.
 */
export function enterCost(tile: Tile, world: WorldConfig): number {
  const t = world.TICK_COST;
  switch (tile) {
    case Tile.EMPTY:
    case Tile.MUSHROOM:
    case Tile.LADDER:
      return t;
    case Tile.GAS:
      return t + world.GAS_COST;
    case Tile.WATER:
      // crossable, but the guaranteed path avoids it when it can (penalty)
      return t + world.WATER_COST + WATER_PENALTY;
    case Tile.DIRT:
      return 2 * t + world.DIG_COST.DIRT;
    case Tile.ROCK:
      return 2 * t + world.DIG_COST.ROCK;
    case Tile.GOLD:
      return 2 * t + world.DIG_COST.GOLD;
    case Tile.UNSTABLE:
      return 2 * t + world.DIG_COST.UNSTABLE;
    default:
      return Infinity; // bedrock
  }
}

/**
 * Dijkstra from `from`: for each cell, the minimum sum of the entry costs of
 * the cells on a path between `from` and that cell (`from` excluded, the
 * arrival cell included).
 *
 * The search state is not just the cell but also how many ticks in a row
 * were spent in water: a path with more than DROWN_TICKS water cells in a row
 * is not valid (the dwarf would drown). That is why the 5-wide river can only
 * be crossed at the fords.
 *
 * From `from` = start it is exactly the energy to reach each cell. From
 * `from` = ladder it is, for each cell, the energy to reach the ladder with a
 * small difference: it counts the cell you are in instead of the ladder (at
 * most one step of difference). Good enough to measure who gets closer.
 */
export function energyField(grid: Grid, from: Point, world: WorldConfig): Float64Array {
  const { dist, runs } = energySearch(grid, from, world);
  const cells = grid.width * grid.height;
  const out = new Float64Array(cells).fill(Infinity);
  for (let i = 0; i < cells; i += 1) {
    for (let r = 0; r < runs; r += 1) out[i] = Math.min(out[i]!, dist[i * runs + r]!);
  }
  return out;
}

/** The guaranteed path from the start to the ladder (the cells, start excluded). */
export function guaranteedPath(level: Level): Point[] {
  const { grid, start } = level.map;
  const { dist, parent, runs } = energySearch(grid, start, level.params.world);
  const target = level.ladder.y * grid.width + level.ladder.x;
  let state = -1;
  for (let r = 0; r < runs; r += 1) {
    if (state < 0 || dist[target * runs + r]! < dist[state]!) state = target * runs + r;
  }
  const path: Point[] = [];
  const startState = (start.y * grid.width + start.x) * runs;
  while (state >= 0 && state !== startState) {
    const cell = Math.floor(state / runs);
    path.push({ x: cell % grid.width, y: Math.floor(cell / grid.width) });
    state = parent[state]!;
  }
  return path.reverse();
}

function energySearch(grid: Grid, from: Point, world: WorldConfig): { dist: Float64Array; parent: Int32Array; runs: number } {
  const { width, height } = grid;
  const runs = world.DROWN_TICKS + 1; // ticks in a row in water: 0..DROWN_TICKS
  const dist = new Float64Array(width * height * runs).fill(Infinity);
  const parent = new Int32Array(width * height * runs).fill(-1);
  const start = (from.y * width + from.x) * runs;
  dist[start] = 0;
  // simple priority queue: a binary heap of [cost, state]
  const heap: Array<[number, number]> = [[0, start]];
  const push = (item: [number, number]): void => {
    heap.push(item);
    let i = heap.length - 1;
    while (i > 0) {
      const up = (i - 1) >> 1;
      if (heap[up]![0] <= heap[i]![0]) break;
      [heap[up], heap[i]] = [heap[i]!, heap[up]!];
      i = up;
    }
  };
  const pop = (): [number, number] => {
    const top = heap[0]!;
    const last = heap.pop()!;
    if (heap.length > 0) {
      heap[0] = last;
      let i = 0;
      for (;;) {
        const l = 2 * i + 1;
        const r = l + 1;
        let m = i;
        if (l < heap.length && heap[l]![0] < heap[m]![0]) m = l;
        if (r < heap.length && heap[r]![0] < heap[m]![0]) m = r;
        if (m === i) break;
        [heap[m], heap[i]] = [heap[i]!, heap[m]!];
        i = m;
      }
    }
    return top;
  };
  while (heap.length > 0) {
    const [d, state] = pop();
    if (d > dist[state]!) continue;
    const index = Math.floor(state / runs);
    const run = state % runs;
    const x = index % width;
    const y = (index - x) / width;
    for (const [dx, dy] of [[0, -1], [1, 0], [0, 1], [-1, 0]] as const) {
      const nx = x + dx;
      const ny = y + dy;
      if (nx < 0 || ny < 0 || nx >= width || ny >= height) continue;
      const tile = getTile(grid, nx, ny);
      const step = enterCost(tile, world);
      if (!Number.isFinite(step)) continue;
      const nextRun = tile === Tile.WATER ? run + 1 : 0;
      if (nextRun >= runs) continue; // you would drown here
      // digging means standing still for a tick: if in water, that is one more water tick
      if (run > 0 && !isPassable(tile) && run + 1 >= runs) continue;
      const next = (ny * width + nx) * runs + nextRun;
      if (d + step < dist[next]!) {
        dist[next] = d + step;
        parent[next] = state;
        push([d + step, next]);
      }
    }
  }
  return { dist, parent, runs };
}

/**
 * Chooses where to put the ladder, among the cells below `minY` reachable
 * within `budget`:
 *   1. if possible, a cell at 60%–100% of `distance` (+2 cells) whose
 *      best path costs at least `atLeast`: the ladder demands spending almost
 *      all the energy well;
 *   2. otherwise a cell at about `distance` in a straight line, shortening
 *      the distance little by little if there is none.
 */
function chooseLadder(
  grid: Grid,
  start: Point,
  fromStart: Float64Array,
  distance: number,
  budget: number,
  atLeast: number,
  rng: Rng,
  minY: number,
): Point | null {
  const usable = (x: number, y: number): boolean => {
    const tile = getTile(grid, x, y);
    return tile !== Tile.WATER && tile !== Tile.BEDROCK && fromStart[y * grid.width + x]! <= budget;
  };
  const demanding: Point[] = [];
  for (let y = minY; y < grid.height - 1; y += 1) {
    for (let x = 1; x < grid.width - 1; x += 1) {
      if (usable(x, y) && fromStart[y * grid.width + x]! >= atLeast && Math.hypot(x - start.x, y - start.y) >= 0.6 * distance && Math.hypot(x - start.x, y - start.y) <= distance + 2) {
        demanding.push({ x, y });
      }
    }
  }
  if (demanding.length > 0) return rng.pick(demanding);
  for (let d = distance; d >= 4; d -= 1) {
    const candidates: Point[] = [];
    for (let y = minY; y < grid.height - 1; y += 1) {
      for (let x = 1; x < grid.width - 1; x += 1) {
        if (usable(x, y) && Math.abs(Math.hypot(x - start.x, y - start.y) - d) <= 1) candidates.push({ x, y });
      }
    }
    if (candidates.length > 0) return rng.pick(candidates);
  }
  return null;
}

/**
 * The river: a strip of water from edge to edge, `width` wide (5: whoever
 * crosses it straight drowns), meandering a little, with 3–4 **fords** 2
 * cells wide. To get across you have to find a ford. Returns the first row
 * below the river (the ladder goes lower).
 */
function placeRiver(grid: Grid, start: Point, width: number, rng: Rng): number {
  const base = rng.int(start.y + 5, Math.min(grid.height - 12, start.y + 8));
  let y = base;
  const rows: number[] = [];
  for (let x = 1; x < grid.width - 1; x += 1) {
    if (x > 1 && rng.chance(0.15)) y = Math.max(start.y + 4, Math.min(base + 2, y + (rng.chance(0.5) ? 1 : -1)));
    rows[x] = y;
  }
  // the fords: columns (in pairs) where the river is only 2 wide
  const fords = new Set<number>();
  const count = rng.int(3, 4);
  for (let i = 0; i < count; i += 1) {
    const x = rng.int(2, grid.width - 4);
    fords.add(x);
    fords.add(x + 1);
  }
  let lowest = 0;
  for (let x = 1; x < grid.width - 1; x += 1) {
    const top = rows[x]!;
    // pools that would touch the river dry up: the river keeps its width
    for (let yy = top - 2; yy <= top + width + 1; yy += 1) {
      if (getTile(grid, x, yy) === Tile.WATER) setTile(grid, x, yy, Tile.DIRT);
    }
    const w = fords.has(x) ? 2 : width;
    const offset = fords.has(x) ? Math.floor((width - 2) / 2) : 0;
    for (let dy = 0; dy < w; dy += 1) setTile(grid, x, top + offset + dy, Tile.WATER);
    lowest = Math.max(lowest, top + width - 1);
  }
  return lowest + 2;
}

/** Gas: the tunnels (outside the starting cave) where a noise field is lowest. */
function placeGas(grid: Grid, start: Point, fraction: number, seed: number): void {
  const cells: Array<{ x: number; y: number; n: number }> = [];
  for (let y = 1; y < grid.height - 1; y += 1) {
    for (let x = 1; x < grid.width - 1; x += 1) {
      if (getTile(grid, x, y) !== Tile.EMPTY || Math.max(Math.abs(x - start.x), Math.abs(y - start.y)) <= 2) continue;
      cells.push({ x, y, n: fractalNoise(x * 0.22, y * 0.22, seed & 0x7fffffff, 2) });
    }
  }
  cells.sort((a, b) => a.n - b.n);
  for (const cell of cells.slice(0, Math.round(cells.length * fraction))) {
    setTile(grid, cell.x, cell.y, Tile.GAS);
  }
}
