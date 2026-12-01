/**
 * Stato del mondo e regole del tick (DESIGN.md §3.3).
 *
 * Il mondo non sa chi controlla i nani: riceve un'azione per nano (dalla
 * tastiera o da una rete neurale) e applica le regole. Non dipende dal DOM,
 * quindi gira identico nel browser, nel Worker e nei test.
 *
 * Fase 4:
 *   - acqua: attraversabile ma costa WATER_COST in più; dopo DROWN_TICKS tick
 *     consecutivi in acqua il nano annega
 *   - roccia instabile: si scava (costa poco), ma dopo COLLAPSE_DELAY tick
 *     crolla: le celle vuote nel raggio diventano detriti e chi c'è dentro muore
 *   - più nani nella stessa miniera: non si bloccano a vicenda, ma l'oro
 *     scavato da uno non c'è più per gli altri. L'ordine in cui agiscono
 *     ruota a ogni tick, così nessuno è sempre il primo
 */

import { WORLD, type Action, type WorldConfig } from '../config.ts';
import { cloneGrid, getTile, setTile, type Grid, type Point } from './grid.ts';
import type { GeneratedMap } from './mapgen.ts';
import { digCost, isDiggable, isPassable, Tile } from './tiles.ts';

export type DeathCause = 'energia' | 'annegato' | 'crollo';

export interface Dwarf {
  readonly id: number;
  x: number;
  y: number;
  energy: number;
  alive: boolean;
  deathCause: DeathCause | null;
  gold: number;
  /** Celle visitate almeno una volta (1 = visitata), per la fitness di esplorazione. */
  readonly visited: Uint8Array;
  uniqueVisited: number;
  /** Tick in cui il nano non si è spostato e non ha scavato. */
  idleTicks: number;
  ticksAlive: number;
  digs: number;
  mushroomsEaten: number;
  /** Tick consecutivi passati in acqua. */
  waterTicks: number;
  lastAction: Action | null;
  lastOutcome: Outcome | null;
}

/** Cosa è successo applicando un'azione. */
export type Outcome = 'move' | 'eat' | 'swim' | 'dig' | 'dig-gold' | 'dig-unstable' | 'bump' | 'idle' | 'dead';

export interface PendingCollapse {
  readonly x: number;
  readonly y: number;
  /** Tick (valore di world.tick) alla cui fine avviene il crollo. */
  readonly at: number;
}

export interface World {
  readonly config: WorldConfig;
  readonly mapSeed: number;
  readonly grid: Grid;
  readonly start: Point;
  readonly dwarves: Dwarf[];
  readonly pendingCollapses: PendingCollapse[];
  /** Crolli avvenuti (per la UI). */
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
    };
    markVisited(dwarf, grid);
    dwarves.push(dwarf);
  }
  return { config, mapSeed: map.seed, grid, start: map.start, dwarves, pendingCollapses: [], collapses: [], tick: 0 };
}

/**
 * Applica l'azione di un nano (punto 2-4 del tick):
 *   - cella attraversabile → si sposta (mangia il fungo; in acqua paga di più)
 *   - cella scavabile → scava e resta fermo (oro +1; la roccia instabile crollerà)
 *   - bedrock o IDLE → nessun effetto (tick fermo)
 * poi scala l'energia: TICK_COST + eventuali costi di scavo e acqua.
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

  // acqua: costa di più e, se ci si resta troppo, si annega
  if (getTile(grid, dwarf.x, dwarf.y) === Tile.WATER) {
    cost += config.WATER_COST;
    dwarf.waterTicks += 1;
    if (outcome === 'move') {
      outcome = 'swim';
    }
  } else {
    dwarf.waterTicks = 0;
  }

  dwarf.energy -= cost;
  dwarf.ticksAlive += 1;
  dwarf.lastAction = action;
  dwarf.lastOutcome = outcome;
  if (dwarf.waterTicks > config.DROWN_TICKS) {
    kill(dwarf, 'annegato');
  } else if (dwarf.energy <= 0) {
    kill(dwarf, 'energia');
  }
  return outcome;
}

/**
 * Un tick completo: un'azione per ogni nano, poi i crolli in scadenza, poi
 * avanza il contatore. `actions[i]` è l'azione del nano con id i; l'ordine in
 * cui vengono applicate ruota a ogni tick.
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

/** Il nano è dentro l'area di un crollo in arrivo? (quello che "sente" come pericolo) */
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
          setTile(world.grid, c.x + dx, c.y + dy, Tile.DIRT); // detriti
        }
      }
    }
    let victims = 0;
    for (const dwarf of world.dwarves) {
      if (dwarf.alive && Math.max(Math.abs(dwarf.x - c.x), Math.abs(dwarf.y - c.y)) <= r) {
        kill(dwarf, 'crollo');
        victims += 1;
      }
    }
    world.collapses.push({ ...c, victims });
  }
  const remaining = world.pendingCollapses.filter((c) => c.at > world.tick);
  world.pendingCollapses.length = 0;
  world.pendingCollapses.push(...remaining);
}

/** La valutazione finisce dopo MAX_TICKS o quando non resta nessun nano vivo. */
export function isOver(world: World): boolean {
  return world.tick >= world.config.MAX_TICKS || world.dwarves.every((d) => !d.alive);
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
