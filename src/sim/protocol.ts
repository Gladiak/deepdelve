/**
 * Messaggi tra la pagina e il Worker dell'evoluzione.
 * I genomi viaggiano come array di numeri (serializzabili con structured clone).
 */

import type { ScenarioId } from '../config.ts';
import type { GenerationStats } from '../evo/population.ts';
import type { NeatGenome } from '../neat/genome.ts';

export type Algorithm = 'mlp' | 'neat';

export type WorkerRequest =
  /** Nuova run: popolazione casuale con questo seed. */
  | { readonly type: 'init'; readonly runSeed: number; readonly scenario: ScenarioId; readonly algorithm: Algorithm }
  /** Evolvi `generations` generazioni, poi manda i migliori. */
  | { readonly type: 'run'; readonly generations: number; readonly topCount: number }
  /** Interrompe un `run` in corso alla fine della generazione corrente. */
  | { readonly type: 'stop' };

export type TopGenome =
  | { readonly kind: 'mlp'; readonly genome: number[]; readonly fitness: number }
  | { readonly kind: 'neat'; readonly neat: NeatGenome; readonly fitness: number };

export type WorkerResponse =
  | { readonly type: 'ready'; readonly runSeed: number; readonly scenario: ScenarioId }
  /** Inviato dopo ogni generazione valutata (per il grafico). */
  | { readonly type: 'generation'; readonly stats: GenerationStats }
  /** Fine di un `run`: i migliori dell'ultima generazione valutata, dal primo in giù. */
  | {
      readonly type: 'done';
      readonly stats: GenerationStats;
      readonly top: readonly TopGenome[];
      readonly stopped: boolean;
    }
  | { readonly type: 'error'; readonly message: string };
