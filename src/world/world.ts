/**
 * Stato del mondo e regole del tick (DESIGN.md §3.3).
 *
 * Il mondo non sa chi controlla i nani: riceve un'azione per nano (dalla
 * tastiera o da una rete neurale) e applica le regole. Non dipende dal DOM,
 * quindi gira identico nel browser, nel Worker e nei test.
 */

import { WORLD, type Action, type WorldConfig } from '../config.ts';
import { cloneGrid, getTile, setTile, type Grid, type Point } from './grid.ts';
import type { GeneratedMap } from './mapgen.ts';
import { digCost, isDiggable, isPassable, Tile } from './tiles.ts';

export interface Dwarf {
  readonly id: number;
  x: number;
  y: number;
  energy: number;
  alive: boolean;
  gold: number;
  /** Celle visitate almeno una volta (1 = visitata), per la fitness di esplorazione. */
  readonly visited: Uint8Array;
  uniqueVisited: number;
  /** Tick in cui il nano non si è spostato e non ha scavato. */
  idleTicks: number;
  ticksAlive: number;
  digs: number;
  mushroomsEaten: number;
  lastAction: Action | null;
  lastOutcome: Outcome | null;
}

/** Cosa è successo applicando un'azione. */
export type Outcome = 'move' | 'eat' | 'dig' | 'dig-gold' | 'bump' | 'idle' | 'dead';

export interface World {
  readonly config: WorldConfig;
  readonly mapSeed: number;
  readonly grid: Grid;
  readonly start: Point;
  readonly dwarves: Dwarf[];
  tick: number;
}

export const ACTION_DELTAS: Readonly<Record<Action, Point>> = {
  UP: { x: 0, y: -1 },
  DOWN: { x: 0, y: 1 },
  LEFT: { x: -1, y: 0 },
  RIGHT: { x: 1, y: 0 },
  IDLE: { x: 0, y: 0 },
};

/** Crea un mondo da una mappa generata (la griglia viene copiata: la mappa resta intatta). */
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
      gold: 0,
      visited: new Uint8Array(grid.width * grid.height),
      uniqueVisited: 0,
      idleTicks: 0,
      ticksAlive: 0,
      digs: 0,
      mushroomsEaten: 0,
      lastAction: null,
      lastOutcome: null,
    };
    markVisited(dwarf, grid);
    dwarves.push(dwarf);
  }
  return { config, mapSeed: map.seed, grid, start: map.start, dwarves, tick: 0 };
}

/**
 * Applica l'azione di un nano (punto 2-4 del tick):
 *   - cella attraversabile → si sposta (e mangia il fungo, se c'è)
 *   - cella scavabile → scava e resta fermo (l'oro vale +1)
 *   - bedrock o IDLE → nessun effetto (tick fermo)
 * poi scala l'energia: TICK_COST + eventuale costo di scavo.
 */
export function applyAction(world: World, dwarf: Dwarf, action: Action): Outcome {
  if (!dwarf.alive) {
    return 'dead';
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
    } else if (isDiggable(target)) {
      cost += digCost(target, config);
      dwarf.digs += 1;
      outcome = 'dig';
      if (target === Tile.GOLD) {
        dwarf.gold += 1;
        outcome = 'dig-gold';
      }
      setTile(grid, tx, ty, Tile.EMPTY);
    } else {
      outcome = 'bump';
    }
  }

  if (outcome === 'idle' || outcome === 'bump') {
    dwarf.idleTicks += 1;
  }

  dwarf.energy -= cost;
  dwarf.ticksAlive += 1;
  dwarf.lastAction = action;
  dwarf.lastOutcome = outcome;
  if (dwarf.energy <= 0) {
    dwarf.energy = 0;
    dwarf.alive = false;
  }
  return outcome;
}

/** Un tick completo: un'azione per ogni nano (in ordine di id), poi avanza il contatore. */
export function stepWorld(world: World, actions: readonly Action[]): Outcome[] {
  const outcomes = world.dwarves.map((dwarf, i) => applyAction(world, dwarf, actions[i] ?? 'IDLE'));
  world.tick += 1;
  return outcomes;
}

/** La valutazione finisce dopo MAX_TICKS o quando non resta nessun nano vivo. */
export function isOver(world: World): boolean {
  return world.tick >= world.config.MAX_TICKS || world.dwarves.every((d) => !d.alive);
}

function markVisited(dwarf: Dwarf, grid: Grid): void {
  const index = dwarf.y * grid.width + dwarf.x;
  if (dwarf.visited[index] === 0) {
    dwarf.visited[index] = 1;
    dwarf.uniqueVisited += 1;
  }
}
