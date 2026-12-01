/**
 * From a saved JSON file to a brain ready to play, with the configuration of
 * the scenario it was evolved in. Single entry point for UI and scripts: it
 * recognizes both layered networks and NEAT genomes (phase 5).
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
  /** The original file: needed to create more identical brains (e.g. one game per dwarf). */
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
