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
 * mushrooms. From level 4 (**hunger**) some ladders are farther than the
 * starting energy allows: there the check is a route that eats mushrooms on
 * the way and still reaches the ladder (`chooseFarLadder`).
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

export type Mechanic = 'hunger' | 'water' | 'collapses' | 'dark' | 'gas';

/** Level from which each mechanic appears. */
export const MECHANIC_FROM: Readonly<Record<Mechanic, number>> = { hunger: 4, water: 7, collapses: 10, dark: 13, gas: 16 };

export interface LevelParams {
  readonly level: number;
  readonly world: WorldConfig;
  readonly map: MapConfig;
  /** Straight-line distance between the start and the ladder. */
  readonly ladderDistance: number;
  /**
   * The largest share of the starting energy the best path to the ladder may
   * cost. It grows going down until TIGHTEN_UNTIL (from 50% to 62%), and the
   * best path costs at least this share minus ENERGY_WINDOW: the deeper you
   * go, the less energy you can waste (§11.4).
   */
  readonly energyBudget: number;
  /**
   * Share of the variants whose ladder is beyond the starting energy (from
   * level 4, hunger): the dwarves must eat on the way. The other variants put
   * the ladder as before.
   */
  readonly farShare: number;
  /** On those variants, the best path without eating costs at least START_ENERGY × this (above 1). */
  readonly hunger: number;
  /** Width of the underground river to swim across (0 = no river). */
  readonly riverWidth: number;
  /** How many fords cross the river: at least and at most. */
  readonly fords: readonly [number, number];
  /** Fraction of the tunnels that become gas. */
  readonly gasFraction: number;
  /** Fraction of the dirt the gas seeps into (only the Gas Vents): it can't be dug around. */
  readonly gasInDirt: number;
  /** Radius of the distance senses (gold, mushrooms, water, gas): it shrinks in the dark. */
  readonly senseRadius: number;
  /** The most the senses can reach whatever was bought (Infinity: no limit; the Blind Depths set one). */
  readonly senseCap: number;
  readonly mechanics: readonly Mechanic[];
  /** The band this level belongs to, past the teaching levels (null before). */
  readonly band: Band | null;
}

/** The themes of the bands, in the order they come (§11.16). */
export const THEMES = ['flooded', 'collapsing', 'dark', 'gassy', 'narrow'] as const;
export type Theme = (typeof THEMES)[number];

export const THEME_NAMES: Readonly<Record<Theme, string>> = {
  flooded: 'the Flooded Deeps',
  collapsing: 'the Shaking Halls',
  dark: 'the Blind Depths',
  gassy: 'the Gas Vents',
  narrow: 'the Narrow Seams',
};

export interface Band {
  /** 0 for the first band. */
  readonly index: number;
  readonly theme: Theme;
  /** How many times the themes have gone round before this band (0 the first time). */
  readonly cycle: number;
  /** The band's first level. */
  readonly from: number;
  /** True on the band's first level, its entrance: the theme is at its strongest there. */
  readonly entrance: boolean;
  /** How strong the theme is on this level: a bit more each cycle, up to a cap, and more at the entrance. */
  readonly strength: number;
}

/** Extra "fake" energy per water cell in the search for the guaranteed path. */
const WATER_PENALTY = 2;

/** The best path costs between (energyBudget − ENERGY_WINDOW) and energyBudget of the starting energy. */
export const ENERGY_WINDOW = 0.2;

/** Sense radius in the light (as in the lab, §4.1). */
export const BASE_SENSE_RADIUS = 8;

const clamp = (v: number, lo: number, hi: number): number => Math.min(hi, Math.max(lo, v));

/**
 * The level up to which the mine keeps tightening: fewer tunnels, more rock,
 * less food, the ladder farther away, a best path that costs more energy.
 * Deeper than this the levels are hard because of their mechanics, not
 * because the tightening goes on: measured, a fully equipped clan stopped at
 * 20–30% at the exam when the tightening ran to level 28 (§11.16).
 */
export const TIGHTEN_UNTIL = 7;

/** Levels over which a mechanic grows after it appears; then it stays as it is (§11.16). */
export const MECHANIC_RAMP = 3;

/**
 * The last teaching level: the last mechanic (gas) has finished growing.
 * After it the mine is cut into bands of BAND_LEVELS levels, each with a
 * theme that strengthens one side of the mine (§11.16). The band's first
 * level is its entrance: the theme is much stronger there, and that level is
 * the wall. The other levels of the band are alike and lighter, so once
 * through the entrance the clan goes down fast. (Measured: with the theme
 * equally strong on every level, the wall showed only at the first band; the
 * clan had learned the themes, and one coming back was nothing new.)
 */
export const TEACHING_LEVELS = MECHANIC_FROM.gas + MECHANIC_RAMP;
export const BAND_LEVELS = 25;
/**
 * Each time the themes come round again they are this much stronger, up to
 * MAX_CYCLE_STRENGTH. With a cap of 1.5 the bands got easier going down (the
 * clan had learned every theme in the first cycle), so the cap is reached
 * later; it can't go on for ever, or the levels stop being solvable.
 */
export const CYCLE_STEP = 0.25;
export const MAX_CYCLE_STRENGTH = 2;
/**
 * How much stronger the theme is on the band's entrance, per theme. Measured
 * (§11.16): a trained clan adapts to most themes in 20–80 generations, so
 * those entrances get a big push; the Shaking Halls are the one theme it
 * learns slowly (at +1.5 their first entrance took 3,145 generations).
 */
export const ENTRANCE_EXTRA: Readonly<Record<Theme, number>> = { flooded: 2, collapsing: 1, dark: 2, gassy: 2, narrow: 2 };

/** The band of `level`, or null for a teaching level. */
export function bandOf(level: number): Band | null {
  if (level <= TEACHING_LEVELS) return null;
  const index = Math.floor((level - TEACHING_LEVELS - 1) / BAND_LEVELS);
  const from = TEACHING_LEVELS + 1 + index * BAND_LEVELS;
  const cycle = Math.floor(index / THEMES.length);
  const entrance = level === from;
  const theme = THEMES[index % THEMES.length]!;
  const strength = Math.min(1 + CYCLE_STEP * cycle, MAX_CYCLE_STRENGTH) + (entrance ? ENTRANCE_EXTRA[theme] : 0);
  return { index, theme, cycle, from, entrance, strength };
}

/**
 * A band's theme on top of the settled parameters of the last teaching
 * level. Each theme was tuned on full descents (§11.16): a theme the clan's
 * purchases already answer (water sense, lantern and keen nose, canary)
 * makes no wall, so the themes push where the purchases don't reach. Every
 * lever keeps growing up to the strongest entrance (MAX_CYCLE_STRENGTH +
 * ENTRANCE_EXTRA), with the levels still solvable there.
 *   flooded:    more water (up to +30%), 1–2 fords on the river, a single one from strength 3;
 *   collapsing: more unstable rock (+2% per unit of strength), more of it next to gold
 *               (at +3% the strongest entrance was a permanent wall: a trained clan's
 *               mean exam stayed at 21–33%, the other themes' at 50%);
 *   dark:       the senses reach at most 4 cells at strength 1, 2 from strength 2.5,
 *               whatever was bought (+1 with the lantern);
 *   gassy:      gas in most tunnels and in the dirt around them, draining 3 + 6·s a tick.
 *               The canary shows where the gas is, so gas that merely costs a bit is
 *               walked round (measured: twice the cost made no wall, eight times halved
 *               the arrivals of a trained clan);
 *   narrow:     a dearer best path (up to 92% of the energy), the ladder farther away, less food.
 */
function withTheme(p: LevelParams, band: Band): LevelParams {
  const s = band.strength;
  switch (band.theme) {
    case 'flooded':
      return {
        ...p,
        fords: s >= 3 ? [1, 1] : s >= 1 ? [1, 2] : [2, 3],
        map: { ...p.map, WATER_FRACTION: p.map.WATER_FRACTION + Math.min(0.3, 0.15 * s) },
      };
    case 'collapsing':
      return { ...p, map: { ...p.map, UNSTABLE_FRACTION: p.map.UNSTABLE_FRACTION + 0.02 * s, UNSTABLE_NEAR_GOLD: Math.min(0.6, p.map.UNSTABLE_NEAR_GOLD + 0.1 * s) } };
    case 'dark':
      return { ...p, senseCap: Math.max(2, Math.round(5.5 - 1.5 * s)) };
    case 'gassy':
      return {
        ...p,
        gasFraction: Math.min(0.8, p.gasFraction + 0.4 * s),
        gasInDirt: Math.min(0.5, 0.25 * s),
        world: { ...p.world, GAS_COST: p.world.GAS_COST * (1 + 2 * s) },
      };
    case 'narrow':
      return {
        ...p,
        energyBudget: Math.min(0.92, p.energyBudget + 0.08 * s),
        ladderDistance: Math.min(28, p.ladderDistance + 6 * s),
        map: { ...p.map, MUSHROOM_DENSITY: p.map.MUSHROOM_DENSITY * (1 - Math.min(0.9, 0.35 * s)) },
      };
  }
}

/** The teaching levels' parameters (deeper levels keep the last ones and add a band's theme). */
function teachingParams(level: number): LevelParams {
  if (!Number.isInteger(level) || level < 1) {
    throw new RangeError(`Invalid level: ${level}`);
  }
  // the tightening stops at TIGHTEN_UNTIL
  const k = Math.min(level, TIGHTEN_UNTIL) - 1;
  const has = (m: Mechanic): boolean => level >= MECHANIC_FROM[m];
  // how far into its ramp a mechanic is: 0 on the level it appears, at most MECHANIC_RAMP
  const ramp = (m: Mechanic): number => clamp(level - MECHANIC_FROM[m], 0, MECHANIC_RAMP);
  const mechanics = (Object.keys(MECHANIC_FROM) as Mechanic[]).filter(has);
  const map: MapConfig = {
    ...MAP,
    // the deeper, the fewer tunnels and the more rock
    EMPTY_FRACTION: clamp(0.3 - 0.008 * k, 0.14, 0.3),
    ROCK_FRACTION: clamp(0.25 + 0.01 * k, 0.25, 0.45),
    // and less food
    MUSHROOM_DENSITY: 0.02 * 0.94 ** k,
    MIN_MUSHROOMS: Math.max(1, 6 - Math.floor(k / 3)),
    WATER_FRACTION: has('water') ? 0.04 + 0.004 * ramp('water') : 0,
    UNSTABLE_FRACTION: has('collapses') ? 0.015 + 0.002 * ramp('collapses') : 0,
    UNSTABLE_NEAR_GOLD: has('collapses') ? 0.25 + 0.01 * ramp('collapses') : 0,
  };
  return {
    level,
    // hunger: the dwarves set out with less in the belly (90, 80, then 70 from level 6,
    // before the river), so much of the map is out of reach without eating; a mushroom is 30.
    // Measured: down to 60 on level 7, with the river, every teaching level after it was a wall
    world: has('hunger') ? { ...WORLD, START_ENERGY: WORLD.START_ENERGY - 10 * (1 + Math.min(2, ramp('hunger'))) } : WORLD,
    map,
    ladderDistance: Math.min(28, 7 + 1.5 * k),
    energyBudget: Math.min(0.85, 0.5 + 0.02 * k),
    // hunger: a third of the ladders out of reach on the starting energy at first, half later
    farShare: has('hunger') ? 0.3 + 0.2 * Math.min(1, ramp('hunger') / 2) : 0,
    hunger: 1 + 0.1 * Math.min(2, ramp('hunger')),
    // you drown after more than DROWN_TICKS (4) ticks in water: 5 wide, crossable only at the fords
    riverWidth: has('water') ? 5 : 0,
    fords: [3, 4],
    gasFraction: has('gas') ? 0.25 + 0.02 * ramp('gas') : 0,
    gasInDirt: 0,
    // in the dark the senses shrink by one cell on each of the first levels, down to 5
    senseRadius: has('dark') ? BASE_SENSE_RADIUS - Math.min(ramp('dark') + 1, 3) : BASE_SENSE_RADIUS,
    senseCap: Infinity,
    mechanics,
    band: null,
  };
}

/** Difficulty parameters of level `n` (§11.4, §11.16): the teaching levels, then the bands. */
export function levelParams(level: number): LevelParams {
  const base = teachingParams(level);
  const band = bandOf(level);
  return band ? { ...withTheme(base, band), band } : base;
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
  /**
   * The mushrooms the guaranteed route eats, in order: empty when the ladder
   * is within the starting energy, one or more when it is farther (hunger).
   */
  readonly meals: readonly Point[];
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
      placeGas(map.grid, start, params.gasFraction, params.gasInDirt, deriveSeed(seed, 'gas'));
    }
    const below = params.riverWidth > 0 ? placeRiver(map.grid, start, params.riverWidth, params.fords, new Rng(deriveSeed(seed, 'river'))) : start.y + 3;
    const fromStart = energyField(map.grid, start, world);
    // its own random stream: the other variants keep the ladder they had before hunger
    const farRng = new Rng(deriveSeed(seed, 'far'));
    const wantFar = params.farShare > 0 && farRng.chance(params.farShare);
    let far = wantFar ? chooseFarLadder(map.grid, start, fromStart, world, params.hunger, farRng, below) : null;
    let ladder = far?.ladder ?? chooseLadder(map.grid, start, fromStart, params.ladderDistance, budget, atLeast, rng, below);
    if (!ladder && params.farShare > 0 && !wantFar) {
      // on the starting energy of hunger there is often no normal ladder below the river: this map gets a far one
      far = chooseFarLadder(map.grid, start, fromStart, world, params.hunger, farRng, below);
      ladder = far?.ladder ?? null;
    }
    if (!ladder) {
      if (attempt >= 50) {
        throw new Error(`Level ${level}: no solvable variant after 50 attempts`);
      }
      continue;
    }
    const under = getTile(map.grid, ladder.x, ladder.y);
    setTile(map.grid, ladder.x, ladder.y, Tile.LADDER);
    const costToLadder = energyField(map.grid, ladder, world);
    return { params, kind, variant, map, ladder, under, costToLadder, startCost: costToLadder[start.y * world.WIDTH + start.x]!, meals: far?.meals ?? [] };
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
export function energyField(grid: Grid, from: Point, world: WorldConfig, mushroomsStop = false): Float64Array {
  const { dist, runs } = energySearch(grid, from, world, mushroomsStop);
  const cells = grid.width * grid.height;
  const out = new Float64Array(cells).fill(Infinity);
  for (let i = 0; i < cells; i += 1) {
    for (let r = 0; r < runs; r += 1) out[i] = Math.min(out[i]!, dist[i * runs + r]!);
  }
  return out;
}

/**
 * The guaranteed path from the start to the ladder (the cells, start
 * excluded). On a far ladder it goes through the meals, one leg at a time,
 * each leg kept off the other mushrooms as in `chooseFarLadder`.
 */
export function guaranteedPath(level: Level): Point[] {
  const { grid, start } = level.map;
  const { world } = level.params;
  if (level.meals.length === 0) return pathBetween(grid, start, level.ladder, world, false);
  const stops = [start, ...level.meals, level.ladder];
  return stops.slice(1).flatMap((to, i) => pathBetween(grid, stops[i]!, to, world, true));
}

/** The cheapest path between two cells (the cells, `from` excluded); see `energySearch` for `mushroomsStop`. */
function pathBetween(grid: Grid, from: Point, to: Point, world: WorldConfig, mushroomsStop: boolean): Point[] {
  const { dist, parent, runs } = energySearch(grid, from, world, mushroomsStop);
  const target = to.y * grid.width + to.x;
  let state = -1;
  for (let r = 0; r < runs; r += 1) {
    if (state < 0 || dist[target * runs + r]! < dist[state]!) state = target * runs + r;
  }
  const path: Point[] = [];
  const startState = (from.y * grid.width + from.x) * runs;
  while (state >= 0 && state !== startState) {
    const cell = Math.floor(state / runs);
    path.push({ x: cell % grid.width, y: Math.floor(cell / grid.width) });
    state = parent[state]!;
  }
  return path.reverse();
}

/**
 * With `mushroomsStop`, a path may end on a mushroom but not go through one
 * (other than `from`): the far-ladder search counts each meal once, and a
 * path that ate a mushroom on the way would eat one the search plans for later.
 */
function energySearch(grid: Grid, from: Point, world: WorldConfig, mushroomsStop = false): { dist: Float64Array; parent: Int32Array; runs: number } {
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
    const here = getTile(grid, x, y);
    if (mushroomsStop && d > 0 && here === Tile.MUSHROOM) continue;
    for (const [dx, dy] of [[0, -1], [1, 0], [0, 1], [-1, 0]] as const) {
      const nx = x + dx;
      const ny = y + dy;
      if (nx < 0 || ny < 0 || nx >= width || ny >= height) continue;
      const tile = getTile(grid, nx, ny);
      // digging from inside gas or water pays the gas or the water for the digging tick too
      const step = enterCost(tile, world) + (isPassable(tile) ? 0 : here === Tile.GAS ? world.GAS_COST : here === Tile.WATER ? world.WATER_COST : 0);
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
 * Energy the guaranteed route must still have at a far ladder: room for
 * mistakes (measured: with 10 the clans learned the far ladders, too slowly).
 */
const FAR_MARGIN = 20;
/** Energy that must be left on arriving at a meal (you die at 0, before eating counts). */
const ALIVE_MARGIN = 2;
/** The most mushrooms the guaranteed route to a far ladder eats. */
export const MAX_MEALS = 3;

/**
 * A ladder out of reach on the starting energy (hunger): a cell whose
 * cheapest path without eating costs at least START_ENERGY × `hunger`, but
 * that a route eating at most MAX_MEALS mushrooms on the way reaches with
 * FAR_MARGIN energy to spare. Null if the map has no such cell (the variant
 * falls back to a normal ladder).
 *
 * The route search works on the mushrooms as stops. For each stop, one
 * energy search gives the cost of reaching every cell without walking through
 * another mushroom. Then, meal after meal, each mushroom gets the most energy
 * a route of that many meals can have on eating it, never eating the same
 * mushroom twice. Each far ladder is reached with the fewest meals that
 * suffice. The search is cautious: it counts no meal eaten by chance and pays
 * again for cells an earlier leg already dug, so a real dwarf on that route
 * has at least that energy.
 */
function chooseFarLadder(
  grid: Grid,
  start: Point,
  fromStart: Float64Array,
  world: WorldConfig,
  hunger: number,
  rng: Rng,
  minY: number,
): { ladder: Point; meals: Point[] } | null {
  const at = (p: Point): number => p.y * grid.width + p.x;
  const mushrooms: Point[] = [];
  for (let y = 1; y < grid.height - 1; y += 1) {
    for (let x = 1; x < grid.width - 1; x += 1) {
      // only the mushrooms within reach of the starting energy can be a first meal, but later ones may be farther
      if (getTile(grid, x, y) === Tile.MUSHROOM && fromStart[y * grid.width + x]! < Infinity) mushrooms.push({ x, y });
    }
  }
  if (mushrooms.length === 0) return null;
  // the field of each mushroom, computed only when a route gets there
  const fields = new Map<number, Float64Array>();
  const fieldOf = (j: number): Float64Array => {
    let f = fields.get(j);
    if (!f) {
      f = energyField(grid, mushrooms[j]!, world, true);
      fields.set(j, f);
    }
    return f;
  };
  const startField = energyField(grid, start, world, true);
  // layers[k][j]: the most energy on eating mushroom j as the (k+1)-th meal, and the meal before (-1: the start)
  const layers: Array<Array<{ energy: number; before: number }>> = [];
  const eatenBefore = (k: number, i: number, j: number): boolean => {
    for (let layer = k, m = i; layer >= 0 && m >= 0; layer -= 1) {
      if (m === j) return true;
      m = layers[layer]![m]!.before;
    }
    return false;
  };
  for (let k = 0; k < MAX_MEALS; k += 1) {
    const layer = mushrooms.map(() => ({ energy: -Infinity, before: -1 }));
    if (k === 0) {
      mushrooms.forEach((m, j) => {
        const left = world.START_ENERGY - startField[at(m)]!;
        if (left >= ALIVE_MARGIN) layer[j] = { energy: left + world.MUSHROOM_ENERGY, before: -1 };
      });
    } else {
      layers[k - 1]!.forEach((from, i) => {
        if (from.energy === -Infinity) return;
        const field = fieldOf(i);
        mushrooms.forEach((m, j) => {
          if (eatenBefore(k - 1, i, j)) return;
          const left = from.energy - field[at(m)]!;
          if (left >= ALIVE_MARGIN && left + world.MUSHROOM_ENERGY > layer[j]!.energy) layer[j] = { energy: left + world.MUSHROOM_ENERGY, before: i };
        });
      });
    }
    layers.push(layer);
  }
  const candidates: Array<{ ladder: Point; k: number; last: number }> = [];
  for (let y = minY; y < grid.height - 1; y += 1) {
    for (let x = 1; x < grid.width - 1; x += 1) {
      const tile = getTile(grid, x, y);
      const cell = y * grid.width + x;
      if (tile === Tile.WATER || tile === Tile.BEDROCK || tile === Tile.MUSHROOM) continue;
      // the ladder replaces the cell: stepping onto it costs a tick, with no digging
      if (fromStart[cell]! - enterCost(tile, world) + enterCost(Tile.LADDER, world) < world.START_ENERGY * hunger) continue;
      // the fewest meals that reach it with the margin
      search: for (let k = 0; k < MAX_MEALS; k += 1) {
        for (let j = 0; j < mushrooms.length; j += 1) {
          const e = layers[k]![j]!.energy;
          if (e !== -Infinity && e - fieldOf(j)[cell]! >= FAR_MARGIN) {
            candidates.push({ ladder: { x, y }, k, last: j });
            break search;
          }
        }
      }
    }
  }
  if (candidates.length === 0) return null;
  const { ladder, k, last } = rng.pick(candidates);
  const meals: Point[] = [];
  for (let layer = k, m = last; layer >= 0 && m >= 0; layer -= 1) {
    meals.push(mushrooms[m]!);
    m = layers[layer]![m]!.before;
  }
  return { ladder, meals: meals.reverse() };
}

/**
 * The river: a strip of water from edge to edge, `width` wide (5: whoever
 * crosses it straight drowns), meandering a little, with 3–4 **fords** 2
 * cells wide. To get across you have to find a ford. Returns the first row
 * below the river (the ladder goes lower).
 */
function placeRiver(grid: Grid, start: Point, width: number, fords: readonly [number, number], rng: Rng): number {
  const base = rng.int(start.y + 5, Math.min(grid.height - 12, start.y + 8));
  let y = base;
  const rows: number[] = [];
  for (let x = 1; x < grid.width - 1; x += 1) {
    if (x > 1 && rng.chance(0.15)) y = Math.max(start.y + 4, Math.min(base + 2, y + (rng.chance(0.5) ? 1 : -1)));
    rows[x] = y;
  }
  // the fords: columns (in pairs) where the river is only 2 wide
  const fordColumns = new Set<number>();
  // one draw whatever the range: the teaching levels' rivers stay as they were
  const count = rng.int(fords[0], fords[1]);
  for (let i = 0; i < count; i += 1) {
    const x = rng.int(2, grid.width - 4);
    fordColumns.add(x);
    fordColumns.add(x + 1);
  }
  let lowest = 0;
  for (let x = 1; x < grid.width - 1; x += 1) {
    const top = rows[x]!;
    // pools that would touch the river dry up: the river keeps its width
    for (let yy = top - 2; yy <= top + width + 1; yy += 1) {
      if (getTile(grid, x, yy) === Tile.WATER) setTile(grid, x, yy, Tile.DIRT);
    }
    const w = fordColumns.has(x) ? 2 : width;
    const offset = fordColumns.has(x) ? Math.floor((width - 2) / 2) : 0;
    for (let dy = 0; dy < w; dy += 1) setTile(grid, x, top + offset + dy, Tile.WATER);
    lowest = Math.max(lowest, top + width - 1);
  }
  return lowest + 2;
}

/**
 * Gas: the tunnels (outside the starting cave) where a noise field is lowest,
 * and, with `dirtFraction` > 0, the dirt where the same field is lowest, so
 * the gas in the dirt gathers around the gas in the tunnels.
 */
function placeGas(grid: Grid, start: Point, fraction: number, dirtFraction: number, seed: number): void {
  const tunnels: Array<{ x: number; y: number; n: number }> = [];
  const dirt: Array<{ x: number; y: number; n: number }> = [];
  for (let y = 1; y < grid.height - 1; y += 1) {
    for (let x = 1; x < grid.width - 1; x += 1) {
      if (Math.max(Math.abs(x - start.x), Math.abs(y - start.y)) <= 2) continue;
      const tile = getTile(grid, x, y);
      const list = tile === Tile.EMPTY ? tunnels : tile === Tile.DIRT && dirtFraction > 0 ? dirt : null;
      list?.push({ x, y, n: fractalNoise(x * 0.22, y * 0.22, seed & 0x7fffffff, 2) });
    }
  }
  for (const [cells, share] of [[tunnels, fraction], [dirt, dirtFraction]] as const) {
    cells.sort((a, b) => a.n - b.n);
    for (const cell of cells.slice(0, Math.round(cells.length * share))) {
      setTile(grid, cell.x, cell.y, Tile.GAS);
    }
  }
}
