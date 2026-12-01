/**
 * Una "replica": più nani che giocano ognuno da solo sulla propria copia
 * della stessa mappa, avanzati insieme un tick alla volta. La UI la usa per
 * mostrare i migliori di una generazione e per confrontare i genomi.
 */

import type { GeneratedMap } from '../world/mapgen.ts';
import type { Episode } from './evaluate.ts';

export interface ReplayEntry {
  readonly label: string;
  readonly episode: Episode;
  /** Fitness ottenuta in valutazione (media sulle mappe), se nota. */
  readonly evaluatedFitness?: number;
}

export class Replay {
  readonly map: GeneratedMap;
  readonly entries: readonly ReplayEntry[];

  constructor(map: GeneratedMap, entries: readonly ReplayEntry[]) {
    this.map = map;
    this.entries = entries;
  }

  get tick(): number {
    return Math.max(0, ...this.entries.map((e) => e.episode.world.tick));
  }

  get done(): boolean {
    return this.entries.every((e) => e.episode.done);
  }

  /** Un tick per ogni nano ancora in gioco. */
  step(): void {
    for (const entry of this.entries) {
      entry.episode.step();
    }
  }
}
