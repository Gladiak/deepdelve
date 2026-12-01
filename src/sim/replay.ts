/**
 * Una "replica" per la UI: uno o più nani sulla stessa mappa, avanzati
 * insieme un tick alla volta. Ogni nano è in una partita (`Match`): da solo
 * nella propria copia della mappa, oppure insieme ad altri nella stessa
 * miniera (scenario con competizione).
 */

import type { Brain } from '../agent/brain.ts';
import type { Dwarf } from '../world/world.ts';
import type { GeneratedMap } from '../world/mapgen.ts';
import type { Match, TickRecord } from './evaluate.ts';

export interface ReplayEntry {
  readonly label: string;
  readonly match: Match;
  /** Indice del nano nella sua partita. */
  readonly slot: number;
  /** Fitness ottenuta in valutazione (media sulle mappe), se nota. */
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

  /** true se tutti i nani sono nella stessa miniera. */
  get shared(): boolean {
    return this.matches.length === 1 && this.entries.length > 1;
  }

  get tick(): number {
    return Math.max(0, ...this.matches.map((m) => m.world.tick));
  }

  get done(): boolean {
    return this.matches.every((m) => m.done);
  }

  /** Un tick per ogni partita ancora in corso. */
  step(): void {
    for (const match of this.matches) {
      match.step();
    }
  }
}
