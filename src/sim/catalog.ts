/**
 * Readable names of the genomes shipped in `genomes/`, shared by browser and terminal.
 */

export const GENOME_NAMES: Readonly<Record<string, string>> = {
  'alpha-champion': 'Alpha champion (layered network)',
  'deep-champion': 'Deep champion (layered network)',
  'classic-rays': 'Layered network, ray view',
  'classic-neat': 'NEAT',
  'classic-student': 'Student of the alpha champion (imitation)',
  'deep-neat': 'NEAT',
  'deep-student': 'Student of the deep champion (imitation)',
};

/** Name to show for a file (e.g. "alpha-champion" or "genomes/alpha-champion.json"). */
export function genomeName(pathOrId: string): string {
  const id = pathOrId.replace(/^.*\//, '').replace(/\.json$/, '');
  return GENOME_NAMES[id] ?? id;
}

/** The two default champions, one per scenario. */
export const DEFAULT_CHAMPIONS = { classic: 'alpha-champion', deep: 'deep-champion' } as const;
