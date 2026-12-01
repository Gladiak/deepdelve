/** Formato JSON dei genomi NEAT (stesso "deep-delve-genome", con kind = "neat"). */

import { SCENARIOS, scenarioConfig, type MemoryMode, type ScenarioId, type SimConfig, type ViewMode } from '../config.ts';
import { GENOME_FORMAT, GENOME_VERSION, type GenomeMeta } from '../sim/genomeFile.ts';
import { compile } from './network.ts';
import type { ConnGene, NeatGenome, NodeGene } from './genome.ts';

export interface NeatGenomeFile {
  readonly format: typeof GENOME_FORMAT;
  readonly version: number;
  readonly kind: 'neat';
  readonly scenario: ScenarioId;
  readonly memory: MemoryMode;
  readonly view: ViewMode;
  readonly neat: NeatGenome;
  readonly meta: GenomeMeta;
}

export function toNeatFile(genome: NeatGenome, config: SimConfig, meta: GenomeMeta = {}): NeatGenomeFile {
  return {
    format: GENOME_FORMAT,
    version: GENOME_VERSION,
    kind: 'neat',
    scenario: config.scenario,
    memory: config.sensors.MEMORY,
    view: config.sensors.VIEW,
    neat: genome,
    meta,
  };
}

export function isNeatFile(data: unknown): boolean {
  return !!data && typeof data === 'object' && (data as { kind?: unknown }).kind === 'neat';
}

export function parseNeatFile(data: unknown): { genome: NeatGenome; config: SimConfig; meta: GenomeMeta } {
  const file = data as Partial<NeatGenomeFile>;
  if (file.format !== GENOME_FORMAT || file.kind !== 'neat' || !file.neat) {
    throw new Error('Non è un genoma NEAT');
  }
  const scenario = file.scenario ?? 'classic';
  if (!(scenario in SCENARIOS)) {
    throw new Error(`Scenario sconosciuto: ${String(scenario)}`);
  }
  const base = scenarioConfig(scenario);
  const config: SimConfig = {
    ...base,
    sensors: { ...base.sensors, MEMORY: file.memory ?? base.sensors.MEMORY, VIEW: file.view ?? base.sensors.VIEW },
  };
  const g = file.neat;
  const okNode = (n: NodeGene): boolean => Number.isInteger(n.id) && ['input', 'bias', 'hidden', 'output'].includes(n.kind);
  const okConn = (c: ConnGene): boolean =>
    Number.isInteger(c.innovation) && Number.isInteger(c.from) && Number.isInteger(c.to) && Number.isFinite(c.weight) && typeof c.enabled === 'boolean';
  if (!Array.isArray(g.nodes) || !Array.isArray(g.conns) || !g.nodes.every(okNode) || !g.conns.every(okConn)) {
    throw new Error('Genoma NEAT non valido');
  }
  const genome: NeatGenome = {
    inputs: g.inputs,
    outputs: g.outputs,
    nodes: g.nodes.map((n) => ({ ...n })),
    conns: g.conns.map((c) => ({ ...c })),
  };
  compile(genome); // lancia un errore se ci sono cicli
  return { genome, config, meta: file.meta ?? {} };
}
