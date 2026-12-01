import { existsSync, mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import { Clan, type HistoryPoint } from '../src/delve/clan.ts';
import { chooseItem, COUNCIL, councilTurn, currentContext, emptyKnowledge, estimate, experienceLine, fittedTrend, RULES_VERSION, type Trial } from '../src/delve/council.ts';
import { createDelveHost, type HostResponse } from '../src/delve/host.ts';
import { knowledgePath, loadKnowledge, saveKnowledge } from '../src/delve/save.ts';

/** A clan with a made-up history on level 1: `drowned` and `arrived` fractions for `count` generations. */
function withHistory(clan: Clan, count: number, arrived: number, drowned: number, from = 0): void {
  for (let i = 0; i < count; i += 1) {
    const p: HistoryPoint = {
      g: from + i, level: clan.frontier, best: 0, mean: 0, arrive: arrived, income: 0,
      outcomes: { arrived, energy: 1 - arrived - drowned, drowned, collapse: 0, timeout: 0 },
    };
    clan.history.push(p);
  }
  clan.generation = from + count;
}

describe('the clan council', () => {
  it('reads the context from what kills the clan most', () => {
    const clan = Clan.create(1);
    clan.history = [];
    withHistory(clan, 5, 0.1, 0.6);
    expect(currentContext(clan)).toBeNull(); // too few generations on the level
    withHistory(clan, 10, 0.1, 0.6, 5);
    expect(currentContext(clan)).toBe('drowned');
  });

  it('buys only what is useful and affordable, keeping the gold for the descent', () => {
    const clan = Clan.create(2);
    clan.history = [];
    withHistory(clan, 20, 0.2, 0.1);
    const k = emptyKnowledge();
    clan.gold = clan.gate().cost + 50; // after the reserve, nothing costs 50
    expect(chooseItem(clan, k)).toBeNull();
    clan.gold = clan.gate().cost + 100;
    expect(chooseItem(clan, k)?.item).toBe('memory'); // the only item ≤ 100 ♦, never tried
    clan.gold = 100_000;
    const choice = chooseItem(clan, k)!;
    expect(['waterSmell', 'lantern', 'canary', 'layers']).not.toContain(choice.item); // not useful on level 1
  });

  it('judges a purchase after the window and learns from it', () => {
    const clan = Clan.create(3);
    clan.history = [];
    withHistory(clan, 30, 0.2, 0.0);
    clan.gold = 100_000;
    const k = emptyKnowledge();
    const first = councilTurn(clan, k);
    expect(first.bought).toBe(true);
    const item = clan.trial!.item;
    expect(clan.chronicle.at(-1)!.text).toContain('The council buys');
    // nothing is judged until the window is over
    withHistory(clan, 10, 0.5, 0.0, clan.generation);
    expect(councilTurn(clan, k).learned).toBe(false);
    withHistory(clan, COUNCIL.TRIAL_WINDOW, 0.5, 0.0, clan.generation);
    clan.autoShop = false;
    expect(councilTurn(clan, k).learned).toBe(true);
    expect(clan.trial).toBeNull();
    const e = estimate(k, 'energy', item);
    expect(e.n).toBe(1);
    expect(e.value).toBeGreaterThan(0.2); // arrivals 20% → 50%, no previous trend
    expect(k.judged).toBe(1);
    expect(clan.chronicle.at(-1)!.kind).toBe('learned');
  });

  it('a purchase whose clan goes down too soon is not judged', () => {
    const clan = Clan.create(4);
    clan.history = [];
    withHistory(clan, 30, 0.2, 0.0);
    clan.gold = 100_000;
    const k = emptyKnowledge();
    councilTurn(clan, k);
    withHistory(clan, 3, 0.9, 0.0, clan.generation);
    clan.frontier = 2; // went down after 3 generations
    clan.autoShop = false;
    expect(councilTurn(clan, k).learned).toBe(false);
    expect(clan.trial).toBeNull();
    expect(k.judged).toBe(0);
  });

  it('its experience is saved to a file shared by every clan', () => {
    const dir = mkdtempSync(join(tmpdir(), 'council-'));
    const path = join(dir, 'knowledge.json');
    const k = emptyKnowledge();
    k.overall.memory = { n: 2, mean: 0.1, v: RULES_VERSION };
    k.contexts.drowned = { waterSmell: { n: 1, mean: 0.3, v: RULES_VERSION } };
    k.judged = 3;
    saveKnowledge(k, path);
    const back = loadKnowledge(path);
    expect(back).toEqual(k);
    expect(estimate(back, 'drowned', 'waterSmell').value).toBeCloseTo(0.15); // one verdict counts half
    expect(estimate(back, 'energy', 'memory').value).toBeCloseTo(0.1 * 0.7 * (2 / 3)); // other contexts ×0.7, two verdicts ×2/3
    expect(loadKnowledge(join(dir, 'missing.json')).judged).toBe(0);
    rmSync(dir, { recursive: true });
  });

  it('the trial survives a save', () => {
    const clan = Clan.create(5);
    clan.history = [];
    withHistory(clan, 30, 0.2, 0.0);
    clan.gold = 100_000;
    councilTurn(clan, emptyKnowledge());
    const back = Clan.fromJSON(JSON.parse(JSON.stringify(clan.toJSON())));
    expect(back.trial).toEqual(clan.trial);
    expect(back.autoShop).toBe(true);
  });
});

describe('the clan council, after bad experiences', () => {
  it('does not buy what has proved harmful: it keeps the gold', () => {
    const clan = Clan.create(6);
    clan.history = [];
    withHistory(clan, 20, 0.2, 0.0);
    clan.gold = clan.gate().cost + 100; // only memory is affordable
    const k = emptyKnowledge();
    k.contexts.energy = { memory: { n: 5, mean: -0.2, v: RULES_VERSION } };
    k.overall.memory = { n: 5, mean: -0.2, v: RULES_VERSION };
    k.judged = 5;
    expect(chooseItem(clan, k)).toBeNull();
  });
});

describe('the council\'s experience ages and can be forgotten', () => {
  it('an estimate from older rules counts half and gets tested again', () => {
    const k = emptyKnowledge();
    k.overall.layers = { n: 1, mean: -0.22 }; // judged before RULES_VERSION existed
    k.contexts.energy = { layers: { n: 1, mean: -0.22 } };
    k.judged = 1;
    const e = estimate(k, 'energy', 'layers');
    expect(e.stale).toBe(true);
    expect(e.value).toBeCloseTo(-0.11);
    expect(e.n).toBe(0); // full exploration bonus: it comes back to the test
    // with a positive verdict under today's rules the estimate becomes current
    const clan = Clan.create(7);
    clan.history = [];
    withHistory(clan, 30, 0.2, 0.0);
    clan.frontier = 10; // the second layer is useful from level 10
    clan.history = clan.history.map((p) => ({ ...p, level: 10 }));
    clan.gold = clan.gate().cost + 900; // only the second layer (900 ♦) or cheaper items
    clan.upgrades = { ...clan.upgrades, memory: true, echo: true, radius: 3, neurons: 5, pickaxe: 2, rations: 3, clan: 5, maps: 3, waterSmell: true };
    const choice = chooseItem(clan, k)!;
    expect(choice.item).toBe('layers');
    expect(choice.stale).toBe(true);
    councilTurn(clan, k);
    expect(clan.chronicle.at(-1)!.text).toContain('testing it again');
    withHistory(clan, COUNCIL.TRIAL_WINDOW, 0.4, 0.0, clan.generation);
    clan.history = clan.history.map((p) => ({ ...p, level: 10 }));
    clan.autoShop = false;
    councilTurn(clan, k);
    const after = k.overall.layers!;
    expect(after.v).toBe(RULES_VERSION);
    expect(after.n).toBe(2); // the old estimate counted as one try
    expect(estimate(k, 'energy', 'layers').stale).toBe(false);
  });

  it('tells at the start what the council remembers', () => {
    const k = emptyKnowledge();
    expect(experienceLine(k, true)).toContain('no experience');
    k.overall.memory = { n: 3, mean: 0.1, v: RULES_VERSION };
    k.overall.layers = { n: 1, mean: -0.2 };
    k.judged = 4;
    expect(experienceLine(k, true)).toBe('The council remembers 4 judged purchases from earlier clans (1 of its estimates come from earlier rules and will be tested again).');
    expect(experienceLine(k, false)).not.toContain('earlier clans');
  });

  it('--forget sets the experience aside as a backup and starts empty', () => {
    const dir = mkdtempSync(join(tmpdir(), 'council-'));
    const savePath = join(dir, 'clan.json');
    const k = emptyKnowledge();
    k.judged = 9;
    saveKnowledge(k, knowledgePath(savePath));
    const messages: HostResponse[] = [];
    const handle = createDelveHost((m) => messages.push(m));
    handle({ type: 'start', savePath, seed: 1, fresh: true, forget: true });
    handle({ type: 'pause', paused: true });
    expect(existsSync(`${knowledgePath(savePath)}.bak`)).toBe(true);
    expect(loadKnowledge(`${knowledgePath(savePath)}.bak`).judged).toBe(9);
    expect(messages.some((m) => m.type === 'message' && m.text.includes('forgets'))).toBe(true);
    const view = messages.filter((m) => m.type === 'view').at(-1);
    expect(view && view.type === 'view' && view.view.chronicle.at(-1)!.text).toContain('no experience');
    rmSync(dir, { recursive: true });
  });
});

describe('cleaner verdicts', () => {
  it('the trend is the slope of a fitted line', () => {
    const rising = Array.from({ length: 20 }, (_, g) => ({ g, value: 0.2 + 0.01 * g }));
    expect(fittedTrend(rising, 40)).toBeCloseTo(0.3); // +1 point per generation, capped at 0.3 per window
    const flat = Array.from({ length: 20 }, (_, g) => ({ g, value: g % 2 ? 0.3 : 0.2 }));
    expect(Math.abs(fittedTrend(flat, 40))).toBeLessThan(0.05);
  });

  it('while the clan improves on its own the council waits', () => {
    const clan = Clan.create(8);
    clan.history = [];
    for (let i = 0; i < 30; i += 1) withHistory(clan, 1, 0.05 + 0.01 * i, 0, i); // +1 point per generation
    clan.gold = 100_000;
    expect(councilTurn(clan, emptyKnowledge()).bought).toBe(false);
    // stuck for long on the level: it buys anyway
    clan.history = [];
    for (let i = 0; i < COUNCIL.STUCK_AFTER; i += 1) withHistory(clan, 1, 0.05 + 0.002 * i, 0, i);
    expect(councilTurn(clan, emptyKnowledge()).bought).toBe(true);
  });

  it('judges on the exam when there are enough exams', () => {
    const clan = Clan.create(9);
    clan.history = [];
    const point = (g: number, arrived: number, exam?: number): HistoryPoint => ({
      g, level: 1, best: 0, mean: 0, arrive: arrived, income: 0,
      outcomes: { arrived, energy: 1 - arrived, drowned: 0, collapse: 0, timeout: 0 },
      ...(exam !== undefined ? { exam } : {}),
    });
    for (let g = 0; g < 40; g += 1) clan.history.push(point(g, 0.2, g % 5 === 4 ? 0.3 : undefined));
    clan.generation = 40;
    clan.gold = 100_000;
    const k = emptyKnowledge();
    councilTurn(clan, k);
    expect(clan.trial?.signal).toBe('exam');
    expect(clan.trial?.before.skill).toBeCloseTo(0.3);
    for (let g = 40; g < 80; g += 1) clan.history.push(point(g, 0.2, g % 5 === 4 ? 0.6 : undefined)); // exam up, training flat
    clan.generation = 80;
    clan.autoShop = false;
    councilTurn(clan, k);
    expect(clan.chronicle.at(-1)!.text).toContain('exam 30% → 60%');
    expect(k.overall[Object.keys(k.overall)[0] as keyof typeof k.overall]!.mean).toBeCloseTo(0.3);
  });

  it('a trial saved by the previous version is dropped, not misjudged', () => {
    const clan = Clan.create(10);
    clan.trial = { item: 'memory', context: 'energy', generation: 0, level: 1, before: { arrived: 0.2, cause: 0.8 }, trend: 0 } as unknown as Trial;
    clan.autoShop = false;
    const k = emptyKnowledge();
    expect(councilTurn(clan, k).learned).toBe(false);
    expect(clan.trial).toBeNull();
    expect(k.judged).toBe(0);
  });
});

