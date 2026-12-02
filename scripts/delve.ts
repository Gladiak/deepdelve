/**
 * The infinite mine without graphics: it takes a clan down the levels and
 * measures how many generations each level takes (DESIGN.md §11.10, tuning).
 *
 *   npm run delve -- --generations 3000
 *   npm run delve -- --minutes 10 --buy greedy --save saves/test.json
 *   npm run delve -- --load saves/clan.json --generations 500
 *   npm run delve -- --load snapshots/deep-clan.json --level 845   start a deep level from a snapshot
 *   npm run delve -- --workers 4            games on 4 worker threads (0: all in this thread)
 *
 * By default the games are played on every core but one (DESIGN.md §11.15);
 * the number of workers never changes the results, only the time.
 *
 * The clan descends as soon as it can. With `--buy greedy` it also buys, every
 * generation, the cheapest useful item it can afford (after setting aside the
 * gold for the next level). With `--buy council` the clan council chooses
 * and learns from its purchases (src/delve/council.ts); its experience is
 * read from and written to `--knowledge` (default: none, starts empty).
 */

import { parseArgs } from 'node:util';
import { Clan, levelCost, requiredRate } from '../src/delve/clan.ts';
import { loadClan, loadKnowledge, saveClan, saveKnowledge } from '../src/delve/save.ts';
import { councilTurn, emptyKnowledge } from '../src/delve/council.ts';
import { price, SHOP } from '../src/delve/shop.ts';
import { defaultWorkers, WorkerPool } from '../src/delve/pool.ts';

const { values } = parseArgs({
  options: {
    seed: { type: 'string', default: '1' },
    generations: { type: 'string', default: '1000' },
    minutes: { type: 'string' },
    buy: { type: 'string', default: 'none' },
    load: { type: 'string' },
    save: { type: 'string' },
    quiet: { type: 'boolean', default: false },
    knowledge: { type: 'string' },
    workers: { type: 'string' },
    level: { type: 'string' },
  },
});

const clan = (values.load ? loadClan(values.load) : null) ?? Clan.create(Number(values.seed));
clan.autoShop = values.buy === 'council';
// experiments on deep levels: put the clan straight there (scripts/snapshot.ts)
if (values.level) clan.moveTo(Number(values.level));
const knowledge = values.knowledge ? loadKnowledge(values.knowledge) : emptyKnowledge();
const maxGenerations = Number(values.generations);
const deadline = values.minutes ? Date.now() + Number(values.minutes) * 60_000 : Infinity;
const workers = values.workers === undefined ? defaultWorkers() : Number(values.workers);
if (!Number.isInteger(workers) || workers < 0) throw new RangeError(`--workers must be 0 or more, not ${values.workers}`);
const pool = workers > 0 ? new WorkerPool(workers) : null;

interface LevelLog {
  start: number;
  firstArrival: number | null;
  skill: number | null;
  done: number | null;
}
const logs = new Map<number, LevelLog>();
const logOf = (level: number): LevelLog => {
  let log = logs.get(level);
  if (!log) {
    log = { start: clan.generation, firstArrival: null, skill: null, done: null };
    logs.set(level, log);
  }
  return log;
};

const t0 = performance.now();
let generations = 0;
console.log(`Clan seed ${clan.seed} · generation ${clan.generation} · level ${clan.frontier} · purchases: ${values.buy}`);
while (generations < maxGenerations && Date.now() < deadline) {
  const report = pool ? await clan.stepWith(pool) : clan.step();
  generations += 1;
  const log = logOf(report.level);
  if (log.firstArrival === null && report.arrive > 0) log.firstArrival = report.generation;
  if (!values.quiet) {
    for (const e of report.events) console.log(`  [gen ${e.g}] ${e.text}`);
  }
  const gate = clan.gate();
  if (gate.skillOk && log.skill === null) log.skill = report.generation;
  if (values.buy === 'greedy') {
    const reserve = gate.skillOk ? gate.cost : gate.cost * 0.5;
    const options = SHOP.filter((i) => i.usefulFrom <= clan.frontier)
      .map((i) => ({ id: i.id, cost: price(clan.upgrades, i.id) }))
      .filter((o): o is { id: typeof o.id; cost: number } => o.cost !== null && clan.gold - o.cost >= reserve)
      .sort((a, b) => a.cost - b.cost);
    if (options[0]) clan.buy(options[0].id);
  }
  if (values.buy === 'council') councilTurn(clan, knowledge);
  if (gate.ready || clan.gate().ready) {
    log.done = report.generation;
    clan.descend();
  }
  if (!values.quiet) {
    for (const e of clan.takeEvents()) console.log(`  [gen ${e.g}] ${e.text}`);
  } else {
    clan.takeEvents();
  }
}
const seconds = (performance.now() - t0) / 1000;
await pool?.close();

console.log('\n   level |  required |  cost |  generations: 1st ladder |   skill |  down | total');
for (const [level, log] of [...logs.entries()].sort((a, b) => a[0] - b[0])) {
  const rel = (g: number | null): string => (g === null ? '-' : String(g - log.start + 1));
  console.log(
    ` ${String(level).padStart(7)} | ${`${Math.round(requiredRate(level) * 100)}%`.padStart(9)} | ${String(levelCost(level)).padStart(5)} | ${rel(log.firstArrival).padStart(24)} | ${rel(log.skill).padStart(7)} | ${rel(log.done).padStart(5)} | ${log.done === null ? '-' : String(log.done + 1)}`,
  );
}
const exam = clan.exam;
console.log(
  `\n${generations} generations in ${seconds.toFixed(1)} s (${((seconds * 1000) / generations).toFixed(0)} ms each, ${workers === 0 ? 'one thread' : `${workers} workers`}) · level ${clan.frontier} · gold ${clan.gold.toFixed(0)} (total ${clan.totalGold.toFixed(0)}) · last exam ${exam ? `${Math.round(exam.rate * 100)}% on level ${exam.level}` : '-'}`,
);
console.log(`Purchases: ${JSON.stringify(clan.upgrades)}`);
console.log(`Living lineages: ${clan.lineages().length} · largest: ${clan.lineages().slice(0, 3).map((l) => `${l.lineage} ${l.count}`).join(', ')}`);
if (values.save) {
  saveClan(clan, values.save);
  console.log(`Saved to ${values.save}`);
}
if (values.buy === 'council') {
  console.log(`Council: ${knowledge.judged} purchases judged · ${Object.entries(knowledge.overall).map(([id, e]) => `${id} ${Math.round(e!.mean * 100)} ×${e!.n}`).join(', ')}`);
  if (values.knowledge) saveKnowledge(knowledge, values.knowledge);
}
