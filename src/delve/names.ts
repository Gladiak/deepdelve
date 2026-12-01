/**
 * Names and lineages of the dwarves (DESIGN.md §11.7).
 *
 * At the start each dwarf of the clan founds a lineage with a name from the
 * list of dwarves in the Poetic Edda (Vǫluspá, stanzas 10–16). A child gets a
 * given name from the same list and the lineage of the parent that won the
 * tournament: "Nori of Durin". With selection the weaker lineages die out and
 * a few end up dominating the clan: the chronicle tells the story.
 */

export const DWARF_NAMES: readonly string[] = [
  'Durin', 'Dvalin', 'Bivor', 'Bavor', 'Bombur', 'Nori', 'Ann', 'Anar', 'Oin', 'Mjodvitnir',
  'Veig', 'Vindalf', 'Thrain', 'Thekk', 'Thorin', 'Thror', 'Vit', 'Lit', 'Nyr', 'Nyrad',
  'Regin', 'Radsvid', 'Fili', 'Kili', 'Fundin', 'Nali', 'Hepti', 'Vili', 'Hannar', 'Svior',
  'Billing', 'Bruni', 'Bild', 'Buri', 'Frar', 'Hornbori', 'Fraeg', 'Loni', 'Aurvang', 'Jari',
  'Eikinskjaldi', 'Draupnir', 'Dolgthrasir', 'Har', 'Haugspori', 'Hlevang', 'Gloin', 'Dori', 'Ori', 'Duf',
  'Andvari', 'Skirfir', 'Virfir', 'Skafid', 'Ai', 'Alf', 'Yngvi', 'Fjalar', 'Frosti', 'Fid',
  'Ginnar', 'Motsognir', 'Nordri', 'Sudri', 'Austri', 'Vestri', 'Althjof', 'Nain', 'Niping', 'Dain',
];

/** "Durin" for the founder of the lineage, "Nori of Durin" for a descendant. */
export function dwarfName(given: string, lineage: string): string {
  return given === lineage ? lineage : `${given} of ${lineage}`;
}

/** A given name for a child of the lineage `lineage` (never the same as the lineage). */
export function childName(lineage: string, pick: (count: number) => number): string {
  const base = lineage.split(' ')[0];
  let name = DWARF_NAMES[pick(DWARF_NAMES.length)]!;
  if (name === base) name = DWARF_NAMES[(DWARF_NAMES.indexOf(name) + 1) % DWARF_NAMES.length]!;
  return name;
}

const EPITHETS: readonly string[] = ['the Young', 'the Grey', 'the Red', 'the Wise', 'the Strong', 'the Black'];

/** The lineage name of founder `index`; past the end of the list an epithet is added (Durin the Young…). */
export function founderLineage(index: number): string {
  const base = DWARF_NAMES[index % DWARF_NAMES.length]!;
  const round = Math.floor(index / DWARF_NAMES.length);
  return round === 0 ? base : `${base} ${EPITHETS[(round - 1) % EPITHETS.length]}`;
}
