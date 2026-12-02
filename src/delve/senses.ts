/**
 * The senses of the infinite-mine dwarves (DESIGN.md §11.8).
 *
 * So that what the clan learns on one level also helps further down, the
 * network **always has the same inputs**, in the same order, from the first
 * level. Even the senses bought in the shop (§11.6) have their slot from the
 * start: until they are bought they are 0, and to the network they are inputs
 * that say nothing (their weights don't matter). When they switch on, the
 * network has to learn to use them.
 *
 *   [0..63]  8 neighbor cells × 8 categories: empty, diggable, gold, food,
 *            water, unstable, ladder, gas (gas looks empty without the canary)
 *   energy
 *   gold dx, gold dy          nearest gold within the sense radius
 *   food dx, food dy          nearest mushroom within the radius
 *   ladder dx, ladder dy      the ladder, only if within the sense radius:
 *   ladder sensed             it has to be searched for (1 when sensed)
 *   visited N/E/S/W           the adjacent cell was already visited: to
 *                             search without going in circles
 *   in water, danger          as in the deep scenario (§3.5)
 *   water dx, water dy        [water sense] nearest water within the radius
 *   in gas, gas dx, gas dy    [canary]
 *   echo N … echo NW          [echo] free space in each of the 8 directions
 *   prev:UP … prev:IDLE       [memory] the action of the previous tick
 */

import { ACTIONS } from '../config.ts';
import { NEIGHBORS, nearestTile } from '../agent/sensors.ts';
import { getTile, type Point } from '../world/grid.ts';
import { isPassable, Tile } from '../world/tiles.ts';
import { inCollapseZone, type Dwarf, type World } from '../world/world.ts';
import { BASE_SENSE_RADIUS, MECHANIC_FROM, type LevelParams } from './levels.ts';

/** The senses bought in the shop. */
export interface Senses {
  readonly waterSmell: boolean;
  readonly canary: boolean;
  readonly echo: boolean;
  readonly memory: boolean;
  /** Extra cells for the distance senses ("radius" purchases). */
  readonly radiusBonus: number;
  readonly lantern: boolean;
}

export const NO_SENSES: Senses = { waterSmell: false, canary: false, echo: false, memory: false, radiusBonus: 0, lantern: false };

export const CATEGORIES = ['empty', 'dig', 'gold', 'food', 'water', 'unstable', 'ladder', 'gas'] as const;

const ECHO_LENGTH = 8;
/** The 4 directions the dwarf can move in (for "already been here"). */
const CARDINAL = [
  { dx: 0, dy: -1, label: 'N' },
  { dx: 1, dy: 0, label: 'E' },
  { dx: 0, dy: 1, label: 'S' },
  { dx: -1, dy: 0, label: 'W' },
] as const;

function buildLabels(): string[] {
  const labels = NEIGHBORS.flatMap((n) => CATEGORIES.map((c) => `${n.label}:${c}`));
  labels.push('energy', 'gold dx', 'gold dy', 'food dx', 'food dy', 'ladder dx', 'ladder dy', 'ladder sensed', 'in water', 'danger');
  labels.push(...CARDINAL.map((c) => `visited ${c.label}`));
  labels.push('water dx', 'water dy', 'in gas', 'gas dx', 'gas dy');
  labels.push(...NEIGHBORS.map((n) => `echo ${n.label}`));
  labels.push(...ACTIONS.map((a) => `prev:${a}`));
  return labels;
}

/** The input labels, in network order. */
export const DELVE_LABELS: readonly string[] = buildLabels();
export const DELVE_INPUTS = DELVE_LABELS.length;

const at = (label: string): number => DELVE_LABELS.indexOf(label);
const I = {
  energy: at('energy'),
  gold: at('gold dx'),
  food: at('food dx'),
  ladder: at('ladder dx'),
  ladderSensed: at('ladder sensed'),
  visited: at('visited N'),
  inWater: at('in water'),
  danger: at('danger'),
  water: at('water dx'),
  inGas: at('in gas'),
  gas: at('gas dx'),
  echo: at('echo N'),
  memory: at('prev:UP'),
} as const;

/** Input groups switched on by each shop sense (for the brain panel). */
export const SENSE_INPUTS: Readonly<Record<'waterSmell' | 'canary' | 'echo' | 'memory', readonly number[]>> = {
  waterSmell: [I.water, I.water + 1],
  canary: [I.inGas, I.gas, I.gas + 1, ...NEIGHBORS.map((_, i) => i * CATEGORIES.length + CATEGORIES.indexOf('gas'))],
  echo: NEIGHBORS.map((_, i) => I.echo + i),
  memory: ACTIONS.map((_, i) => I.memory + i),
};

/**
 * Radius of the distance senses: the level's own (shorter in the dark), with
 * the lantern cancelling half of the reduction, plus the "radius" purchases.
 */
export function senseRadius(params: LevelParams, senses: Senses): number {
  const darkness = BASE_SENSE_RADIUS - params.senseRadius;
  const left = senses.lantern ? Math.floor(darkness / 2) : darkness;
  // the Blind Depths cap the senses whatever was bought; the lantern still gives one cell
  const cap = params.senseCap + (senses.lantern ? 1 : 0);
  return Math.min(cap, BASE_SENSE_RADIUS - left + senses.radiusBonus);
}

/** The category of a cell for the senses (−1 for bedrock: all zeros). */
export function delveCategory(tile: Tile, canary: boolean): number {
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
      return 4;
    case Tile.UNSTABLE:
      return 5;
    case Tile.LADDER:
      return 6;
    case Tile.GAS:
      return canary ? 7 : 0;
    default:
      return -1;
  }
}

/** Reads all of the dwarf's senses. `radius` is already the level's one with the purchases. */
export function readDelveSensors(world: World, dwarf: Dwarf, ladder: Point, radius: number, senses: Senses): Float64Array {
  const input = new Float64Array(DELVE_INPUTS);
  const grid = world.grid;
  NEIGHBORS.forEach((n, i) => {
    const category = delveCategory(getTile(grid, dwarf.x + n.dx, dwarf.y + n.dy), senses.canary);
    if (category >= 0) input[i * CATEGORIES.length + category] = 1;
  });
  input[I.energy] = Math.min(1, dwarf.energy / world.config.START_ENERGY);

  const toward = (target: Point | null, index: number): void => {
    if (target) {
      input[index] = (target.x - dwarf.x) / radius;
      input[index + 1] = (target.y - dwarf.y) / radius;
    }
  };
  toward(nearestTile(grid, dwarf, radius, Tile.GOLD), I.gold);
  toward(nearestTile(grid, dwarf, radius, Tile.MUSHROOM), I.food);

  // the ladder has to be searched for: it is sensed only within the radius, like gold
  if (ladderSensed(dwarf, ladder, radius)) {
    input[I.ladder] = (ladder.x - dwarf.x) / ladderRadius(radius);
    input[I.ladder + 1] = (ladder.y - dwarf.y) / ladderRadius(radius);
    input[I.ladderSensed] = 1;
  }
  CARDINAL.forEach((c, i) => {
    const x = dwarf.x + c.dx;
    const y = dwarf.y + c.dy;
    if (x >= 0 && y >= 0 && x < grid.width && y < grid.height && dwarf.visited[y * grid.width + x]) input[I.visited + i] = 1;
  });

  input[I.inWater] = Math.min(1, dwarf.waterTicks / Math.max(1, world.config.DROWN_TICKS));
  input[I.danger] = inCollapseZone(world, dwarf) ? 1 : 0;

  if (senses.waterSmell) toward(nearestTile(grid, dwarf, radius, Tile.WATER), I.water);
  if (senses.canary) {
    input[I.inGas] = getTile(grid, dwarf.x, dwarf.y) === Tile.GAS ? 1 : 0;
    toward(nearestTile(grid, dwarf, radius, Tile.GAS), I.gas);
  }
  if (senses.echo) {
    NEIGHBORS.forEach((n, i) => {
      let free = 0;
      for (let step = 1; step <= ECHO_LENGTH; step += 1) {
        if (!isPassable(getTile(grid, dwarf.x + n.dx * step, dwarf.y + n.dy * step))) break;
        free += 1;
      }
      input[I.echo + i] = free / ECHO_LENGTH;
    });
  }
  if (senses.memory && dwarf.lastAction) {
    input[I.memory + ACTIONS.indexOf(dwarf.lastAction)] = 1;
  }
  return input;
}

/**
 * The ladder is sensed a little farther than gold and food: LADDER_EXTRA
 * cells beyond the sense radius. On the first levels it is felt almost from
 * the start; deeper down (farther ladders, darkness) it really has to be
 * searched for.
 */
export const LADDER_EXTRA = 4;

export function ladderRadius(radius: number): number {
  return radius + LADDER_EXTRA;
}

/** Does the dwarf sense the ladder? Only within `ladderRadius(radius)` (Chebyshev distance). */
export function ladderSensed(from: Point, ladder: Point, radius: number): boolean {
  return Math.max(Math.abs(ladder.x - from.x), Math.abs(ladder.y - from.y)) <= ladderRadius(radius);
}

/** The level from which a sense becomes really useful (for the shop). */
export const SENSE_USEFUL_FROM = { waterSmell: MECHANIC_FROM.water, canary: MECHANIC_FROM.gas, echo: 1, memory: 1 } as const;
