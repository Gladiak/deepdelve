/**
 * The clan council: it learns from experience what is worth buying
 * (DESIGN.md §11.14).
 *
 * The dwarves learn to dig; the council learns how to spend the gold. It is a
 * *contextual bandit*, the simplest form of reinforcement learning, fit for
 * rare decisions:
 *
 *   1. context: what kills the clan most right now on the frontier level
 *      (energy, drowning, collapses, or wandering until the time runs out),
 *      read from how the last training games ended;
 *   2. choice: for that context the council keeps an estimate of how much
 *      each item helped in the past, and buys the most promising one it can
 *      afford after keeping the gold for the next descent. A small bonus for
 *      items tried less often (UCB) makes it try new things now and then;
 *   3. trial: after a purchase it watches the next TRIAL_WINDOW generations
 *      and compares the arrivals at the ladder (and the cause of death it
 *      wanted to fix) with the TRIAL_WINDOW before, minus the trend the clan
 *      already had: the clan improves on its own too, and that is not the
 *      item's merit. The result updates the estimate.
 *
 * The estimates are the council's *experience* and live in a file of their
 * own (saves/knowledge.json) shared by every clan: a new clan starts from
 * scratch as dwarves, but its council already knows what helped before.
 */

import { averageOutcomes, Clan, OUTCOME_WINDOW, type HistoryPoint, type Outcomes } from './clan.ts';
import { owned, price, SHOP, shopItem, type ItemId } from './shop.ts';

export type Context = 'energy' | 'drowned' | 'collapse' | 'timeout';

export const CONTEXTS: readonly Context[] = ['energy', 'drowned', 'collapse', 'timeout'];

/** How the council speaks of each context. */
export const CONTEXT_TEXT: Readonly<Record<Context, string>> = {
  energy: 'they run out of energy',
  drowned: 'they drown',
  collapse: 'they get buried',
  timeout: 'they wander',
};

export const COUNCIL = {
  /** Generations compared before and after a purchase. */
  TRIAL_WINDOW: 30,
  /** If the clan descends earlier, a trial with at least this many generations still counts. */
  MIN_AFTER: 10,
  /** No purchase in the first generations on a level: the "before" must be measured. */
  MIN_ON_LEVEL: 10,
  /** Estimate of an item never tried (in any context). */
  PRIOR: 0.02,
  /** An estimate from other contexts counts less than one from this context. */
  GLOBAL_WEIGHT: 0.7,
  /** Size of the "try what you know little" bonus (UCB). */
  EXPLORE: 0.08,
  /** How much a drop of the cause of death counts, next to the arrivals. */
  CAUSE_WEIGHT: 0.5,
} as const;

/**
 * Version of the game rules the council's experience refers to. **Bump it
 * whenever a change can alter what an item is worth**: levels, shop items and
 * prices, senses, brain growth, mutation, fitness. Estimates made under an
 * older version are not thrown away but age (see `estimate`): the council
 * re-tests them instead of trusting them.
 *   1: the first council.
 *   2: each layer mutates on its own scale (the second layer stopped breaking).
 */
export const RULES_VERSION = 2;

/** How much an estimate from older rules still counts. */
export const STALE_WEIGHT = 0.5;

export interface Estimate {
  /** Purchases judged. */
  readonly n: number;
  /** Average gain: arrivals in fractions (0.1 = +10 points), beyond the trend. */
  readonly mean: number;
  /** RULES_VERSION when it was last updated (missing = before versions existed). */
  readonly v?: number;
}

/** Made under older rules? */
export function isStale(e: Estimate): boolean {
  return (e.v ?? 1) !== RULES_VERSION;
}

export interface Knowledge {
  readonly format: 'deep-delve-knowledge';
  readonly version: 1;
  /** Estimates per context and item. */
  contexts: Partial<Record<Context, Partial<Record<ItemId, Estimate>>>>;
  /** Estimates per item, all contexts together. */
  overall: Partial<Record<ItemId, Estimate>>;
  /** Purchases judged so far (for the exploration bonus). */
  judged: number;
}

export function emptyKnowledge(): Knowledge {
  return { format: 'deep-delve-knowledge', version: 1, contexts: {}, overall: {}, judged: 0 };
}

export function parseKnowledge(data: unknown): Knowledge {
  const k = data as Partial<Knowledge>;
  if (!k || k.format !== 'deep-delve-knowledge' || k.version !== 1) throw new Error('Not a council knowledge file');
  return { format: 'deep-delve-knowledge', version: 1, contexts: k.contexts ?? {}, overall: k.overall ?? {}, judged: k.judged ?? 0 };
}

/** A purchase being judged (saved with the clan). */
export interface Trial {
  readonly item: ItemId;
  readonly context: Context;
  readonly generation: number;
  readonly level: number;
  /** Arrivals and the context's cause of death in the window before. */
  readonly before: { readonly arrived: number; readonly cause: number };
  /** How much the arrivals were already improving on their own, over one window. */
  readonly trend: number;
}

function frontierPoints(clan: Clan, level = clan.frontier): HistoryPoint[] {
  return clan.history.filter((p) => p.level === level && p.outcomes);
}

/** What kills the clan most in the last generations on the frontier, or null if there is not enough to say. */
export function currentContext(clan: Clan): Context | null {
  const points = frontierPoints(clan);
  if (points.length < COUNCIL.MIN_ON_LEVEL) return null;
  const o = averageOutcomes(points.slice(-OUTCOME_WINDOW))!;
  return CONTEXTS.reduce((best, c) => (o[c] > o[best] ? c : best), CONTEXTS[0]!);
}

/** The council's estimate for an item in a context, and how many judged purchases it rests on. */
/**
 * The council's estimate for an item in a context. An estimate made under
 * older rules (`isStale`) counts half and as if it had never been tried, so
 * the exploration bonus brings it back to the test: experience ages instead
 * of being trusted forever or thrown away.
 */
export function estimate(knowledge: Knowledge, context: Context, item: ItemId): { value: number; n: number; from: 'context' | 'overall' | 'prior'; stale: boolean } {
  const read = (e: Estimate, weight: number, from: 'context' | 'overall') =>
    isStale(e) ? { value: e.mean * weight * STALE_WEIGHT, n: 0, from, stale: true } : { value: e.mean * weight, n: e.n, from, stale: false };
  const local = knowledge.contexts[context]?.[item];
  if (local && local.n > 0) return read(local, 1, 'context');
  const overall = knowledge.overall[item];
  if (overall && overall.n > 0) return read(overall, COUNCIL.GLOBAL_WEIGHT, 'overall');
  return { value: COUNCIL.PRIOR, n: 0, from: 'prior', stale: false };
}

export interface Choice {
  readonly item: ItemId;
  readonly cost: number;
  readonly context: Context;
  readonly value: number;
  readonly n: number;
  readonly from: 'context' | 'overall' | 'prior';
  readonly stale: boolean;
}

/**
 * The item the council would buy now, or null: no context yet, a trial still
 * running, no useful item affordable after keeping the gold for the descent,
 * or only items that experience says don't help (score ≤ 0).
 */
export function chooseItem(clan: Clan, knowledge: Knowledge): Choice | null {
  const context = currentContext(clan);
  if (!context || clan.trial) return null;
  const reserve = clan.gate().cost;
  const total = knowledge.judged;
  let best: (Choice & { score: number }) | null = null;
  for (const item of SHOP) {
    const cost = price(clan.upgrades, item.id);
    if (cost === null || item.usefulFrom > clan.frontier || clan.gold - reserve < cost) continue;
    const e = estimate(knowledge, context, item.id);
    // an estimate from older rules may still push an item, but not forbid it: it must be tested again
    const base = e.stale ? Math.max(0, e.value) : e.value;
    const score = base + COUNCIL.EXPLORE * Math.sqrt(Math.log(total + 2) / (e.n + 1));
    // an item that has proved useless or harmful, even counting the exploration bonus: keep the gold
    if (score <= 0) continue;
    if (!best || score > best.score + 1e-9 || (Math.abs(score - best.score) <= 1e-9 && cost < best.cost)) {
      best = { item: item.id, cost, context, value: e.value, n: e.n, from: e.from, stale: e.stale, score };
    }
  }
  if (!best) return null;
  const { score: _score, ...choice } = best;
  return choice;
}

export interface CouncilReport {
  /** The knowledge changed (a trial was judged): save it. */
  readonly learned: boolean;
  /** Something was bought: save the clan. */
  readonly bought: boolean;
}

/**
 * One council turn, after a generation: first judge the running trial if its
 * window is over (or the clan left the level), then maybe buy something.
 */
export function councilTurn(clan: Clan, knowledge: Knowledge): CouncilReport {
  let learned = false;
  if (clan.trial) learned = judgeTrial(clan, knowledge);
  if (!clan.autoShop) return { learned, bought: false };
  const choice = chooseItem(clan, knowledge);
  if (!choice) return { learned, bought: false };
  const points = frontierPoints(clan).slice(-COUNCIL.TRIAL_WINDOW);
  const before = averageOutcomes(points)!;
  const half = Math.floor(points.length / 2);
  const early = averageOutcomes(points.slice(0, half))?.arrived ?? before.arrived;
  const late = averageOutcomes(points.slice(half))?.arrived ?? before.arrived;
  const item = shopItem(choice.item);
  const why = choice.stale
    ? 'its old estimate comes from earlier rules: testing it again'
    : choice.from === 'context'
      ? `when ${CONTEXT_TEXT[choice.context]} it gained ${signed(choice.value)} over ${choice.n} ${choice.n === 1 ? 'try' : 'tries'}`
      : choice.from === 'overall'
        ? `it gained ${signed(choice.value / COUNCIL.GLOBAL_WEIGHT)} in other situations (${choice.n} ${choice.n === 1 ? 'try' : 'tries'})`
        : 'trying it for the first time';
  const result = clan.buy(choice.item, `The council buys ${item.name} (${choice.cost} ♦) because ${CONTEXT_TEXT[choice.context]}: ${why}.`);
  if (!result.ok) return { learned, bought: false };
  clan.trial = {
    item: choice.item,
    context: choice.context,
    generation: clan.generation,
    level: clan.frontier,
    before: { arrived: before.arrived, cause: before[choice.context] },
    // the arrivals were already changing by (late − early) every half window: twice that over a window
    trend: Math.max(-0.2, Math.min(0.2, 2 * (late - early))),
  };
  return { learned, bought: true };
}

/** Judges the running trial if it is over; true if the knowledge changed. */
function judgeTrial(clan: Clan, knowledge: Knowledge): boolean {
  const trial = clan.trial!;
  const after = clan.history.filter((p) => p.level === trial.level && p.g >= trial.generation && p.outcomes);
  const left = clan.frontier !== trial.level;
  if (after.length < COUNCIL.TRIAL_WINDOW && !left) return false; // still watching
  clan.trial = null;
  if (after.length < COUNCIL.MIN_AFTER) return false; // the clan went down too soon to tell
  const o = averageOutcomes(after.slice(0, COUNCIL.TRIAL_WINDOW)) as Outcomes;
  const arrivedGain = o.arrived - trial.before.arrived;
  const causeDrop = trial.before.cause - o[trial.context];
  const gain = arrivedGain + COUNCIL.CAUSE_WEIGHT * causeDrop - trial.trend;
  update(knowledge, trial.context, trial.item, gain);
  const item = shopItem(trial.item);
  clan.event(
    'learned',
    `The council judges ${item.name} after ${Math.min(after.length, COUNCIL.TRIAL_WINDOW)} generations: arrivals ${pct(trial.before.arrived)} → ${pct(o.arrived)}, ${causeName(trial.context)} ${pct(trial.before.cause)} → ${pct(o[trial.context])}; ${signed(gain)} beyond the trend.`,
  );
  return true;
}

function update(knowledge: Knowledge, context: Context, item: ItemId, gain: number): void {
  const add = (e: Estimate | undefined): Estimate => {
    // an estimate from older rules counts as a single try: the new verdict weighs as much as all of it
    const before = e && isStale(e) ? { n: Math.min(e.n, 1), mean: e.mean } : e;
    const n = (before?.n ?? 0) + 1;
    return { n, mean: (before?.mean ?? 0) + (gain - (before?.mean ?? 0)) / n, v: RULES_VERSION };
  };
  const ctx = (knowledge.contexts[context] ??= {});
  ctx[item] = add(ctx[item]);
  knowledge.overall[item] = add(knowledge.overall[item]);
  knowledge.judged += 1;
}

function causeName(context: Context): string {
  return { energy: 'exhausted', drowned: 'drowned', collapse: 'buried', timeout: 'wandering' }[context];
}

function pct(v: number): string {
  return `${Math.round(v * 100)}%`;
}

/** A gain in points: +12, −3. */
export function signed(v: number): string {
  const points = Math.round(v * 100);
  return `${points >= 0 ? '+' : '−'}${Math.abs(points)}`;
}

/** For the shop: the council's estimate of every item in the current context. */
export function estimates(clan: Clan, knowledge: Knowledge): { context: Context | null; items: Partial<Record<ItemId, { value: number; n: number; stale: boolean }>> } {
  const context = currentContext(clan);
  const items: Partial<Record<ItemId, { value: number; n: number; stale: boolean }>> = {};
  if (context) {
    for (const item of SHOP) {
      if (owned(clan.upgrades, item.id) < item.max) {
        const e = estimate(knowledge, context, item.id);
        items[item.id] = { value: e.value, n: e.n, stale: e.stale };
      }
    }
  }
  return { context, items };
}

/** A one-line summary of the experience, for the chronicle at the start of a game. */
export function experienceLine(knowledge: Knowledge, newClan: boolean): string {
  if (knowledge.judged === 0) return 'The council starts with no experience: it will learn from its purchases.';
  const entries = Object.values(knowledge.overall).filter((e): e is Estimate => Boolean(e));
  const stale = entries.filter(isStale).length;
  const from = newClan ? ' from earlier clans' : '';
  const old = stale > 0 ? ` (${stale} of its estimates come from earlier rules and will be tested again)` : '';
  return `The council remembers ${knowledge.judged} judged purchases${from}${old}.`;
}

