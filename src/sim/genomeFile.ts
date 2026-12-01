/**
 * Formato JSON per salvare e caricare un genoma (DESIGN.md §6.3), così un
 * nano si può riprodurre, confrontare e condividere.
 */

import { BRAIN_SHAPE } from '../config.ts';
import type { ActivationName } from '../nn/activations.ts';
import { parameterCount, type NetworkShape } from '../nn/network.ts';

export const GENOME_FORMAT = 'deep-delve-genome';
export const GENOME_VERSION = 1;

export interface GenomeMeta {
  readonly runSeed?: number;
  readonly generation?: number;
  readonly fitness?: number;
  readonly savedAt?: string;
  readonly note?: string;
}

export interface GenomeFile {
  readonly format: typeof GENOME_FORMAT;
  readonly version: number;
  readonly shape: NetworkShape;
  readonly genome: number[];
  readonly meta: GenomeMeta;
}

export interface LoadedGenome {
  readonly genome: Float64Array;
  readonly shape: NetworkShape;
  readonly meta: GenomeMeta;
}

export function toGenomeFile(genome: ArrayLike<number>, shape: NetworkShape = BRAIN_SHAPE, meta: GenomeMeta = {}): GenomeFile {
  return {
    format: GENOME_FORMAT,
    version: GENOME_VERSION,
    shape: { sizes: [...shape.sizes], activations: [...shape.activations] },
    genome: Array.from(genome),
    meta,
  };
}

const ACTIVATION_NAMES: readonly string[] = ['tanh', 'sigmoid', 'relu', 'linear'];

/** Valida un oggetto letto da JSON; lancia un errore leggibile se non è un genoma valido. */
export function parseGenomeFile(data: unknown): LoadedGenome {
  if (!data || typeof data !== 'object') {
    throw new Error('Il file non contiene un oggetto JSON');
  }
  const file = data as Partial<GenomeFile>;
  if (file.format !== GENOME_FORMAT) {
    throw new Error(`Formato sconosciuto: atteso "${GENOME_FORMAT}"`);
  }
  if (file.version !== GENOME_VERSION) {
    throw new Error(`Versione ${String(file.version)} non supportata (attesa ${GENOME_VERSION})`);
  }
  const shape = file.shape;
  if (
    !shape ||
    !Array.isArray(shape.sizes) ||
    !Array.isArray(shape.activations) ||
    !shape.sizes.every((s) => Number.isInteger(s) && s > 0) ||
    !shape.activations.every((a) => ACTIVATION_NAMES.includes(a)) ||
    shape.activations.length !== shape.sizes.length - 1
  ) {
    throw new Error('Forma della rete non valida');
  }
  if (!Array.isArray(file.genome) || !file.genome.every((v) => typeof v === 'number' && Number.isFinite(v))) {
    throw new Error('Il genoma deve essere un array di numeri finiti');
  }
  const cleanShape: NetworkShape = {
    sizes: [...shape.sizes],
    activations: shape.activations.map((a) => a as ActivationName),
  };
  if (file.genome.length !== parameterCount(cleanShape)) {
    throw new Error(`Il genoma ha ${file.genome.length} parametri, la forma ne richiede ${parameterCount(cleanShape)}`);
  }
  return { genome: Float64Array.from(file.genome), shape: cleanShape, meta: file.meta ?? {} };
}

/** true se la forma coincide con quella del cervello attuale. */
export function sameShape(a: NetworkShape, b: NetworkShape): boolean {
  return (
    a.sizes.length === b.sizes.length &&
    a.sizes.every((s, i) => s === b.sizes[i]) &&
    a.activations.every((act, i) => act === b.activations[i])
  );
}
