/**
 * JSON format to save and load a genome (DESIGN.md §6.3), so a dwarf can be
 * reproduced, compared and shared.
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
  /** Scenario the genome was evolved for (absent in the alpha files = classic). */
  readonly scenario?: ScenarioId;
  /** Memory used (if it differs from the scenario's, the network shape changes). */
  readonly memory?: MemoryMode;
  /** View used (phase 5); absent = the scenario's. */
  readonly view?: ViewMode;
  readonly shape: NetworkShape;
  readonly genome: number[];
  readonly meta: GenomeMeta;
}

export interface LoadedGenome {
  readonly scenario: ScenarioId;
  /** The scenario's configuration with the file's memory: the one the genome must be played with. */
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

/** Validates an object read from JSON; throws a readable error if it is not a valid genome. */
export function parseGenomeFile(data: unknown): LoadedGenome {
  if (!data || typeof data !== 'object') {
    throw new Error('The file does not contain a JSON object');
  }
  const file = data as Partial<GenomeFile>;
  if (file.format !== GENOME_FORMAT) {
    throw new Error(`Unknown format: expected "${GENOME_FORMAT}"`);
  }
  if (file.version !== GENOME_VERSION) {
    throw new Error(`Version ${String(file.version)} not supported (expected ${GENOME_VERSION})`);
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
    throw new Error('Invalid network shape');
  }
  if (!Array.isArray(file.genome) || !file.genome.every((v) => typeof v === 'number' && Number.isFinite(v))) {
    throw new Error('The genome must be an array of finite numbers');
  }
  const cleanShape: NetworkShape = {
    sizes: [...shape.sizes],
    activations: shape.activations.map((a) => a as ActivationName),
  };
  if (file.genome.length !== parameterCount(cleanShape)) {
    throw new Error(`The genome has ${file.genome.length} parameters, the shape requires ${parameterCount(cleanShape)}`);
  }
  const scenario = file.scenario ?? 'classic';
  if (!(scenario in SCENARIOS)) {
    throw new Error(`Unknown scenario: ${String(scenario)}`);
  }
  const base = scenarioConfig(scenario);
  const memory = file.memory ?? base.sensors.MEMORY;
  if (!['none', 'action', 'hidden'].includes(memory)) {
    throw new Error(`Unknown memory: ${String(memory)}`);
  }
  const view = file.view ?? base.sensors.VIEW;
  if (!['grid3', 'grid5', 'rays'].includes(view)) {
    throw new Error(`Unknown view: ${String(view)}`);
  }
  const config: SimConfig = { ...base, sensors: { ...base.sensors, MEMORY: memory, VIEW: view } };
  const expected = brainShape(config);
  if (!sameShape(cleanShape, expected)) {
    throw new Error(
      `The file's network is [${cleanShape.sizes.join(', ')}], scenario "${scenario}" with memory "${memory}" requires [${expected.sizes.join(', ')}]`,
    );
  }
  return { scenario, config, genome: Float64Array.from(file.genome), shape: cleanShape, meta: file.meta ?? {} };
}

/** true if the shape matches the current brain's. */
export function sameShape(a: NetworkShape, b: NetworkShape): boolean {
  return (
    a.sizes.length === b.sizes.length &&
    a.sizes.every((s, i) => s === b.sizes[i]) &&
    a.activations.every((act, i) => act === b.activations[i])
  );
}
