/**
 * Makes a snapshot of a clan: its brains, purchases and gold, without its
 * story (history, chronicle, hall of fame), so the file stays small. Deep
 * levels can then be tried from an advanced clan without descending all the
 * way first (DESIGN.md §11.16).
 *
 *   npm run snapshot -- --load saves/clan.json --save snapshots/deep-clan.json
 *   npm run snapshot -- --load saves/clan.json --level 845 --save snapshots/gas.json
 *
 * To play from a snapshot (it is never changed unless `--save` names it):
 *
 *   npm run delve -- --load snapshots/deep-clan.json --level 845 --generations 300 --buy council
 */

import { parseArgs } from 'node:util';
import { statSync } from 'node:fs';
import { loadClan, saveClan } from '../src/delve/save.ts';

const { values } = parseArgs({
  options: {
    load: { type: 'string' },
    save: { type: 'string' },
    level: { type: 'string' },
  },
});

if (!values.load || !values.save) {
  console.error('Usage: npm run snapshot -- --load <clan save> --save <snapshot> [--level <n>]');
  process.exit(1);
}
const clan = loadClan(values.load);
if (!clan) {
  console.error(`No clan save at ${values.load}`);
  process.exit(1);
}
if (values.level) clan.moveTo(Number(values.level));
clan.forgetStory();
saveClan(clan, values.save);
const kb = Math.round(statSync(values.save).size / 1024);
console.log(
  `Snapshot of clan ${clan.seed} at level ${clan.frontier}, generation ${clan.generation}: ${clan.members.length} dwarves, purchases ${JSON.stringify(clan.upgrades)} · ${kb} KB in ${values.save}`,
);
