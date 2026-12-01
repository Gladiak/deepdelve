/**
 * Formato JSON per salvare e caricare un genoma (DESIGN.md §6.3), così un
 * nano si può riprodurre, confrontare e condividere.
 */

import { BRAIN_SHAPE, SCENARIOS, scenarioConfig, type MemoryMode, type ScenarioId, type SimConfig, type ViewMode } from '../config.ts';
import { brainShape } from '../agent/brain.ts';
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
  /** Scenario per cui il genoma è stato evoluto (assente nei file dell'alpha = classic). */
  readonly scenario?: ScenarioId;
  /** Memoria usata (se diversa da quella dello scenario cambia la forma della rete). */
  readonly memory?: MemoryMode;
  /** Vista usata (fase 5); assente = quella dello scenario. */
  readonly view?: ViewMode;
  readonly shape: NetworkShape;
  readonly genome: number[];
  readonly meta: GenomeMeta;
}

export interface LoadedGenome {
  readonly scenario: ScenarioId;
  /** Configurazione dello scenario con la memoria del file: quella con cui il genoma va giocato. */
  readonly config: SimConfig;
  readonly genome: Float64Array;
  readonly shape: NetworkShape;
  readonly meta: GenomeMeta;
}

export function toGenomeFile(
  genome: ArrayLike<number>,
  shape: NetworkShape = BRAIN_SHAPE,
  meta: GenomeMeta = {},
  scenario: ScenarioId = 'classic',
  memory: MemoryMode = scenarioConfig(scenario).sensors.MEMORY,
  view: ViewMode = scenarioConfig(scenario).sensors.VIEW,
): GenomeFile {
  return {
    format: GENOME_FORMAT,
    version: GENOME_VERSION,
    scenario,
    memory,
    view,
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
  const scenario = file.scenario ?? 'classic';
  if (!(scenario in SCENARIOS)) {
    throw new Error(`Scenario sconosciuto: ${String(scenario)}`);
  }
  const base = scenarioConfig(scenario);
  const memory = file.memory ?? base.sensors.MEMORY;
  if (!['none', 'action', 'hidden'].includes(memory)) {
    throw new Error(`Memoria sconosciuta: ${String(memory)}`);
  }
  const view = file.view ?? base.sensors.VIEW;
  if (!['grid3', 'grid5', 'rays'].includes(view)) {
    throw new Error(`Vista sconosciuta: ${String(view)}`);
  }
  const config: SimConfig = { ...base, sensors: { ...base.sensors, MEMORY: memory, VIEW: view } };
  const expected = brainShape(config);
  if (!sameShape(cleanShape, expected)) {
    throw new Error(
      `La rete del file è [${cleanShape.sizes.join(', ')}], lo scenario "${scenario}" con memoria "${memory}" richiede [${expected.sizes.join(', ')}]`,
    );
  }
  return { scenario, config, genome: Float64Array.from(file.genome), shape: cleanShape, meta: file.meta ?? {} };
}

/** true se la forma coincide con quella del cervello attuale. */
export function sameShape(a: NetworkShape, b: NetworkShape): boolean {
  return (
    a.sizes.length === b.sizes.length &&
    a.sizes.every((s, i) => s === b.sizes[i]) &&
    a.activations.every((act, i) => act === b.activations[i])
  );
}
