/**
 * A "replay" for the UI: one or more dwarves on the same map, advanced
 * together one tick at a time. Each dwarf is in a game (`Match`): alone in its
 * own copy of the map, or together with others in the same mine (scenario
 * with competition).
 */

import type { Brain } from '../agent/brain.ts';
import type { Dwarf } from '../world/world.ts';
import type { GeneratedMap } from '../world/mapgen.ts';
import type { Match, TickRecord } from './evaluate.ts';

export interface ReplayEntry {
  readonly label: string;
  readonly match: Match;
  /** Index of the dwarf in its game. */
  readonly slot: number;
  /** Fitness obtained in evaluation (mean over the maps), if known. */
  readonly evaluatedFitness?: number;
}

export function entryDwarf(entry: ReplayEntry): Dwarf {
  return entry.match.dwarf(entry.slot);
}

export function entryBrain(entry: ReplayEntry): Brain {
  return entry.match.brains[entry.slot]!;
}

export function entryLast(entry: ReplayEntry): TickRecord | null {
  return entry.match.last[entry.slot] ?? null;
}

export class Replay {
  readonly map: GeneratedMap;
  readonly entries: readonly ReplayEntry[];
  private readonly matches: readonly Match[];

  constructor(map: GeneratedMap, entries: readonly ReplayEntry[]) {
    this.map = map;
    this.entries = entries;
    this.matches = [...new Set(entries.map((e) => e.match))];
  }

  /** true if all the dwarves are in the same mine. */
  get shared(): boolean {
    return this.matches.length === 1 && this.entries.length > 1;
  }

  get tick(): number {
    return Math.max(0, ...this.matches.map((m) => m.world.tick));
  }

  get done(): boolean {
    return this.matches.every((m) => m.done);
  }

  /** One tick for every game still in progress. */
  step(): void {
    for (const match of this.matches) {
      match.step();
    }
  }
}
