/**
 * Nomi leggibili dei genomi inclusi in `genomes/`, condivisi da browser e terminale.
 */

export const GENOME_NAMES: Readonly<Record<string, string>> = {
  'alpha-champion': 'Campione alpha (rete a strati)',
  'deep-champion': 'Campione profondo (rete a strati)',
  'classic-rays': 'Rete a strati, vista a raggi',
  'classic-neat': 'NEAT',
  'classic-student': 'Allievo del campione alpha (imitation)',
  'deep-neat': 'NEAT',
  'deep-student': 'Allievo del campione profondo (imitation)',
};

/** Nome da mostrare per un file (es. "alpha-champion" o "genomes/alpha-champion.json"). */
export function genomeName(pathOrId: string): string {
  const id = pathOrId.replace(/^.*\//, '').replace(/\.json$/, '');
  return GENOME_NAMES[id] ?? id;
}

/** I due campioni di default, uno per scenario. */
export const DEFAULT_CHAMPIONS = { classic: 'alpha-champion', deep: 'deep-champion' } as const;
