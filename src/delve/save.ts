/**
 * Saving the clan to a file (DESIGN.md §11.7): `saves/clan.json`.
 *
 * We first write a temporary file and then rename it: if the program stops
 * halfway, the previous save stays intact.
 */

import { existsSync, mkdirSync, readFileSync, renameSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { Clan } from './clan.ts';
import { emptyKnowledge, parseKnowledge, type Knowledge } from './council.ts';

export const DEFAULT_SAVE = 'saves/clan.json';

export function loadClan(path: string): Clan | null {
  if (!existsSync(path)) return null;
  return Clan.fromJSON(JSON.parse(readFileSync(path, 'utf8')));
}

export function saveClan(clan: Clan, path: string): void {
  mkdirSync(dirname(path), { recursive: true });
  const tmp = `${path}.tmp`;
  writeFileSync(tmp, JSON.stringify(clan.toJSON()));
  renameSync(tmp, path);
}

/** The council's experience lives next to the clan save and is shared by every clan in that folder. */
export function knowledgePath(savePath: string): string {
  return join(dirname(savePath), 'knowledge.json');
}

export function loadKnowledge(path: string): Knowledge {
  if (!existsSync(path)) return emptyKnowledge();
  return parseKnowledge(JSON.parse(readFileSync(path, 'utf8')));
}

export function saveKnowledge(knowledge: Knowledge, path: string): void {
  mkdirSync(dirname(path), { recursive: true });
  const tmp = `${path}.tmp`;
  writeFileSync(tmp, JSON.stringify(knowledge, null, 1));
  renameSync(tmp, path);
}

/**
 * Sets the council's experience aside (`--forget`): the file is renamed to
 * knowledge.json.bak (replacing an older backup), never deleted. Returns the
 * backup path, or null if there was no experience yet.
 */
export function forgetKnowledge(path: string): string | null {
  if (!existsSync(path)) return null;
  const backup = `${path}.bak`;
  renameSync(path, backup);
  return backup;
}
