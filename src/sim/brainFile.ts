/**
 * Da un file JSON salvato a un cervello pronto a giocare, con la
 * configurazione dello scenario in cui è stato evoluto. Punto unico per UI e
 * script: riconosce sia le reti a strati sia i genomi NEAT (fase 5).
 */

import { mlpBrainFromGenome, type Brain } from '../agent/brain.ts';
import type { SimConfig } from '../config.ts';
import { isNeatFile, parseNeatFile } from '../neat/file.ts';
import { NeatBrain } from '../neat/network.ts';
import { parseGenomeFile, type GenomeMeta } from './genomeFile.ts';

export interface LoadedBrain {
  readonly brain: Brain;
  readonly config: SimConfig;
  readonly meta: GenomeMeta;
  /** Il file originale: serve per creare altri cervelli identici (es. una partita per nano). */
  readonly file: unknown;
}

export function loadBrain(data: unknown): LoadedBrain {
  if (isNeatFile(data)) {
    const loaded = parseNeatFile(data);
    return { brain: new NeatBrain(loaded.genome, loaded.config), config: loaded.config, meta: loaded.meta, file: data };
  }
  const loaded = parseGenomeFile(data);
  return { brain: mlpBrainFromGenome(loaded.genome, loaded.config), config: loaded.config, meta: loaded.meta, file: data };
}
