/**
 * World state and tick rules (DESIGN.md §3.3).
 *
 * The world does not know who controls the dwarves: it receives one action per
 * dwarf (from the keyboard or from a neural network) and applies the rules. It
 * does not depend on the screen, so it runs identically in the game, in
 * worker threads and in the tests.
 *
 * Phase 4:
 *   - water: passable but costs WATER_COST extra; after DROWN_TICKS consecutive
 *     ticks in water the dwarf drowns
 *   - unstable rock: can be dug (cheaply), but after COLLAPSE_DELAY ticks it
 *     collapses: the empty cells in the radius become rubble and whoever is
 *     inside dies
 *   - several dwarves in the same mine: they do not block each other, but gold
 *     dug by one is gone for the others. The order in which they act rotates
 *     every tick, so nobody always goes first
 *
 * Phase 6 (infinite mine):
 *   - ladder: a dwarf that steps onto it has cleared the level and leaves the
 *     map (it stays alive, with the energy and gold it had, but no longer acts)
 *   - gas: passable, but costs GAS_COST extra on every tick spent inside it
 */

import { WORLD, type Action, type WorldConfig } from '../config.ts';
import { cloneGrid, getTile, setTile, type Grid, type Point } from './grid.ts';
import type { GeneratedMap } from './mapgen.ts';
import { digCost, isDiggable, isPassable, Tile } from './tiles.ts';

export type DeathCause = 'energy' | 'drowned' | 'collapse';

export interface Dwarf {
  readonly id: number;
  x: number;
  y: number;
  energy: number;
  alive: boolean;
  deathCause: DeathCause | null;
  gold: number;
  /** Cells visited at least once (1 = visited), for the exploration fitness. */
  readonly visited: Uint8Array;
  uniqueVisited: number;
  /** Ticks in which the dwarf neither moved nor dug. */
  idleTicks: number;
  ticksAlive: number;
  digs: number;
  mushroomsEaten: number;
  /** Consecutive ticks spent in water. */
  waterTicks: number;
  lastAction: Action | null;
  lastOutcome: Outcome | null;
  /** Reached the ladder (phase 6): it has finished the level and no longer acts. */
  escaped: boolean;
  /** Tick in which it reached the ladder (-1 if it never got there). */
  escapeTick: number;
}

/** What happened when an action was applied. */
export type Outcome = 'move' | 'eat' | 'swim' | 'gas' | 'exit' | 'dig' | 'dig-gold' | 'dig-unstable' | 'bump' | 'idle' | 'dead';

export interface PendingCollapse {
  readonly x: number;
  readonly y: number;
  /** Tick (value of world.tick) at whose end the collapse happens. */
  readonly at: number;
}

export interface World {
  readonly config: WorldConfig;
  readonly mapSeed: number;
  readonly grid: Grid;
  readonly start: Point;
  readonly dwarves: Dwarf[];
  readonly pendingCollapses: PendingCollapse[];
  /** Collapses that have happened (for the UI). */
  readonly collapses: Array<PendingCollapse & { readonly victims: number }>;
  tick: number;
}

export const ACTION_DELTAS: Readonly<Record<Action, Point>> = {
  UP: { x: 0, y: -1 },
  DOWN: { x: 0, y: 1 },
  LEFT: { x: -1, y: 0 },
  RIGHT: { x: 1, y: 0 },
  IDLE: { x: 0, y: 0 },
};

/** Creates a world from a generated map (the grid is copied: the map stays untouched). */
export function createWorld(map: GeneratedMap, dwarfCount = 1, config: WorldConfig = WORLD): World {
  const grid = cloneGrid(map.grid);
  const dwarves: Dwarf[] = [];
  for (let id = 0; id < dwarfCount; id += 1) {
    const dwarf: Dwarf = {
      id,
      x: map.start.x,
      y: map.start.y,
      energy: config.START_ENERGY,
      alive: true,
      deathCause: null,
      gold: 0,
      visited: new Uint8Array(grid.width * grid.height),
      uniqueVisited: 0,
      idleTicks: 0,
      ticksAlive: 0,
      digs: 0,
      mushroomsEaten: 0,
      waterTicks: 0,
      lastAction: null,
      lastOutcome: null,
      escaped: false,
      escapeTick: -1,
    };
    markVisited(dwarf, grid);
    dwarves.push(dwarf);
  }
  return { config, mapSeed: map.seed, grid, start: map.start, dwarves, pendingCollapses: [], collapses: [], tick: 0 };
}

/**
 * Applies one dwarf's action (steps 2-4 of the tick):
 *   - passable cell → it moves (eats the mushroom; pays more in water)
 *   - diggable cell → it digs and stays in place (gold +1; unstable rock will collapse)
 *   - bedrock or IDLE → no effect (idle tick)
 * then subtracts energy: TICK_COST + any digging and water costs.
 */
export function applyAction(world: World, dwarf: Dwarf, action: Action): Outcome {
  if (!dwarf.alive) {
    return 'dead';
  }
  if (dwarf.escaped) {
    return 'exit';
  }
  const { config, grid } = world;
  let cost = config.TICK_COST;
  let outcome: Outcome = 'idle';

  if (action !== 'IDLE') {
    const delta = ACTION_DELTAS[action];
    const tx = dwarf.x + delta.x;
    const ty = dwarf.y + delta.y;
    const target = getTile(grid, tx, ty);

    if (isPassable(target)) {
      dwarf.x = tx;
      dwarf.y = ty;
      outcome = 'move';
      if (target === Tile.MUSHROOM) {
        dwarf.energy += config.MUSHROOM_ENERGY;
        dwarf.mushroomsEaten += 1;
        setTile(grid, tx, ty, Tile.EMPTY);
        outcome = 'eat';
      }
      markVisited(dwarf, grid);
      if (target === Tile.LADDER) {
        // level cleared: no cost for this tick, the dwarf leaves
        dwarf.escaped = true;
        dwarf.escapeTick = world.tick;
        dwarf.ticksAlive += 1;
        dwarf.lastAction = action;
        dwarf.lastOutcome = 'exit';
        return 'exit';
      }
    } else if (isDiggable(target)) {
      cost += digCost(target, config);
      dwarf.digs += 1;
      outcome = 'dig';
      if (target === Tile.GOLD) {
        dwarf.gold += 1;
        outcome = 'dig-gold';
      }
      if (target === Tile.UNSTABLE) {
        world.pendingCollapses.push({ x: tx, y: ty, at: world.tick + config.COLLAPSE_DELAY });
        outcome = 'dig-unstable';
      }
      setTile(grid, tx, ty, Tile.EMPTY);
    } else {
      outcome = 'bump';
    }
  }

  if (outcome === 'idle' || outcome === 'bump') {
    dwarf.idleTicks += 1;
  }

  // water: costs more and, if you stay in too long, you drown
  if (getTile(grid, dwarf.x, dwarf.y) === Tile.WATER) {
    cost += config.WATER_COST;
    dwarf.waterTicks += 1;
    if (outcome === 'move') {
      outcome = 'swim';
    }
  } else {
    dwarf.waterTicks = 0;
  }
  if (getTile(grid, dwarf.x, dwarf.y) === Tile.GAS) {
    cost += config.GAS_COST;
    if (outcome === 'move') {
      outcome = 'gas';
    }
  }

  dwarf.energy -= cost;
  dwarf.ticksAlive += 1;
  dwarf.lastAction = action;
  dwarf.lastOutcome = outcome;
  if (dwarf.waterTicks > config.DROWN_TICKS) {
    kill(dwarf, 'drowned');
  } else if (dwarf.energy <= 0) {
    kill(dwarf, 'energy');
  }
  return outcome;
}

/**
 * One full tick: one action per dwarf, then the collapses that are due, then
 * the counter advances. `actions[i]` is the action of the dwarf with id i; the
 * order in which they are applied rotates every tick.
 */
export function stepWorld(world: World, actions: readonly Action[]): Outcome[] {
  const n = world.dwarves.length;
  const outcomes: Outcome[] = new Array<Outcome>(n).fill('dead');
  for (let k = 0; k < n; k += 1) {
    const i = (k + world.tick) % n;
    outcomes[i] = applyAction(world, world.dwarves[i]!, actions[i] ?? 'IDLE');
  }
  resolveCollapses(world);
  world.tick += 1;
  return outcomes;
}

/** Is the dwarf inside the area of an upcoming collapse? (what it "senses" as danger) */
export function inCollapseZone(world: World, p: Point): boolean {
  const r = world.config.COLLAPSE_RADIUS;
  return world.pendingCollapses.some((c) => Math.max(Math.abs(c.x - p.x), Math.abs(c.y - p.y)) <= r);
}

function resolveCollapses(world: World): void {
  const r = world.config.COLLAPSE_RADIUS;
  const due = world.pendingCollapses.filter((c) => c.at <= world.tick);
  if (due.length === 0) {
    return;
  }
  for (const c of due) {
    for (let dy = -r; dy <= r; dy += 1) {
      for (let dx = -r; dx <= r; dx += 1) {
        const t = getTile(world.grid, c.x + dx, c.y + dy);
        if (t === Tile.EMPTY || t === Tile.MUSHROOM) {
          setTile(world.grid, c.x + dx, c.y + dy, Tile.DIRT); // rubble
        }
      }
    }
    let victims = 0;
    for (const dwarf of world.dwarves) {
      if (dwarf.alive && !dwarf.escaped && Math.max(Math.abs(dwarf.x - c.x), Math.abs(dwarf.y - c.y)) <= r) {
        kill(dwarf, 'collapse');
        victims += 1;
      }
    }
    world.collapses.push({ ...c, victims });
  }
  const remaining = world.pendingCollapses.filter((c) => c.at > world.tick);
  world.pendingCollapses.length = 0;
  world.pendingCollapses.push(...remaining);
}

/** The dwarf is still playing: alive and not yet out through the ladder. */
export function isActive(dwarf: Dwarf): boolean {
  return dwarf.alive && !dwarf.escaped;
}

/** The evaluation ends after MAX_TICKS or when no dwarf is playing any more. */
export function isOver(world: World): boolean {
  return world.tick >= world.config.MAX_TICKS || !world.dwarves.some(isActive);
}

function kill(dwarf: Dwarf, cause: DeathCause): void {
  dwarf.alive = false;
  dwarf.energy = 0;
  dwarf.deathCause = cause;
}

function markVisited(dwarf: Dwarf, grid: Grid): void {
  const index = dwarf.y * grid.width + dwarf.x;
  if (dwarf.visited[index] === 0) {
    dwarf.visited[index] = 1;
    dwarf.uniqueVisited += 1;
  }
}
