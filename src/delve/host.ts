/**
 * The clan evolving in the background (DESIGN.md §11.7), in a worker_thread:
 * the screen stays smooth while the generations are computed.
 *
 * Fixed pace: at most `pace` generations per second, the same on every
 * computer (with turbo, as fast as possible). After each generation it sends
 * the screen a "view" of the clan; it saves every so often and when something
 * important happens (purchases, descents, lessons).
 *
 * With `workers` > 0 the games of each generation are played by a worker
 * pool (DESIGN.md §11.15). The generation is then asynchronous, and the
 * screen's requests that change the clan (purchases, descent, lessons,
 * saving) wait in a queue until it is over: the clan only changes between
 * generations, as without the pool. Pause and turbo only touch the pace and
 * are applied at once.
 */

import { averageOutcomes, Clan, memberName, OUTCOME_WINDOW, type LevelStart, type Outcomes, type ChronicleEvent, type Demo, type ExamResult, type Gate, type HistoryPoint } from './clan.ts';
import { hiddenOf } from './grow.ts';
import { forgetKnowledge, knowledgePath, loadClan, loadKnowledge, saveClan, saveKnowledge } from './save.ts';
import { COUNCIL, councilTurn, emptyKnowledge, estimates, experienceLine, type Context, type Knowledge } from './council.ts';
import { price, SHOP, shopItem, type ItemId, type Upgrades } from './shop.ts';
import { WorkerPool } from './pool.ts';

export type HostRequest =
  | { readonly type: 'start'; readonly savePath: string; readonly seed: number; readonly fresh: boolean; readonly forget?: boolean; readonly workers?: number }
  | { readonly type: 'pause'; readonly paused: boolean }
  | { readonly type: 'turbo'; readonly on: boolean }
  | { readonly type: 'buy'; readonly id: ItemId }
  | { readonly type: 'descend' }
  | { readonly type: 'auto'; readonly on: boolean }
  | { readonly type: 'autoShop'; readonly on: boolean }
  | { readonly type: 'lesson'; readonly demos: Demo[] }
  | { readonly type: 'save' }
  /** Stops the generations and the worker pool (the tests; the game just exits). */
  | { readonly type: 'stop' };

export interface ClanView {
  readonly seed: number;
  readonly generation: number;
  readonly frontier: number;
  readonly gold: number;
  readonly totalGold: number;
  readonly gate: Gate;
  readonly autoDescend: boolean;
  /** The council: on/off, what it is judging, and its estimates for the current situation. */
  readonly council: {
    readonly on: boolean;
    readonly context: Context | null;
    readonly trial: { readonly item: string; readonly done: number; readonly window: number } | null;
    readonly estimates: Partial<Record<ItemId, { value: number; n: number; stale: boolean }>>;
    readonly judged: number;
  };
  readonly upgrades: Upgrades;
  readonly prices: Readonly<Record<string, number | null>>;
  readonly hidden: number[];
  readonly population: number;
  readonly trainMaps: number;
  readonly lineages: ReadonlyArray<{ readonly lineage: string; readonly count: number }>;
  readonly champion: { readonly name: string; readonly genome: number[]; readonly hidden: number[] };
  readonly exam: ExamResult | null;
  readonly history: readonly HistoryPoint[];
  readonly chronicle: readonly ChronicleEvent[];
  /** The champion when the clan arrived at the frontier (the "before" of the before/after race). */
  readonly levelStart: LevelStart | null;
  /** How training games on the frontier ended in the first and in the last generations on it. */
  readonly outcomesThen: Outcomes | null;
  readonly outcomesNow: Outcomes | null;
  readonly hall: ReadonlyArray<{ readonly level: number; readonly generation: number; readonly name: string; readonly genome: number[]; readonly hidden: number[]; readonly examRate: number }>;
}

export type HostResponse =
  | { readonly type: 'view'; readonly view: ClanView; readonly paused: boolean; readonly turbo: boolean; readonly gensPerSecond: number }
  | { readonly type: 'message'; readonly text: string; readonly bad: boolean }
  | { readonly type: 'saved'; readonly path: string }
  | { readonly type: 'error'; readonly message: string };

/** Generations per second without turbo. */
export const PACE = 4;
const AUTOSAVE_EVERY = 25;

/** "Then" = the first generations on the frontier level, "now" = the last ones. */
function outcomeWindows(clan: Clan): { outcomesThen: Outcomes | null; outcomesNow: Outcomes | null } {
  const points = clan.history.filter((p) => p.level === clan.frontier && p.outcomes);
  return {
    outcomesThen: averageOutcomes(points.slice(0, OUTCOME_WINDOW)),
    outcomesNow: points.length >= 2 * OUTCOME_WINDOW ? averageOutcomes(points.slice(-OUTCOME_WINDOW)) : null,
  };
}

/** What the screen needs, without the genomes of the whole clan. */
export function clanView(clan: Clan, knowledge: Knowledge = emptyKnowledge()): ClanView {
  const e = estimates(clan, knowledge);
  const trial = clan.trial;
  const best = clan.members[0]!;
  return {
    seed: clan.seed,
    generation: clan.generation,
    frontier: clan.frontier,
    gold: clan.gold,
    totalGold: clan.totalGold,
    gate: clan.gate(),
    autoDescend: clan.autoDescend,
    council: {
      on: clan.autoShop,
      context: e.context,
      trial: trial
        ? { item: shopItem(trial.item).name, done: Math.min(COUNCIL.TRIAL_WINDOW, Math.max(0, clan.generation - trial.generation)), window: COUNCIL.TRIAL_WINDOW }
        : null,
      estimates: e.items,
      judged: knowledge.judged,
    },
    upgrades: clan.upgrades,
    prices: Object.fromEntries(SHOP.map((i) => [i.id, price(clan.upgrades, i.id)])),
    hidden: hiddenOf(clan.shape),
    population: clan.members.length,
    trainMaps: clan.trainMapCount,
    lineages: clan.lineages().slice(0, 5),
    champion: { name: memberName(best), genome: Array.from(best.genome), hidden: hiddenOf(clan.shape) },
    exam: clan.exam,
    history: clan.history.slice(-400),
    chronicle: clan.chronicle.slice(-40),
    hall: clan.hall,
    levelStart: clan.levelStart,
    ...outcomeWindows(clan),
  };
}

export function createDelveHost(post: (message: HostResponse) => void): (message: HostRequest) => void {
  let clan: Clan | null = null;
  let savePath = '';
  let knowledge: Knowledge = emptyKnowledge();
  let knowledgeFile = '';
  let paused = false;
  let turbo = false;
  let timer: ReturnType<typeof setTimeout> | null = null;
  let lastSave = 0;
  let gensDone = 0;
  let rateStart = Date.now();
  let gensPerSecond = 0;
  let pool: WorkerPool | null = null;
  /** A generation is waiting for the pool: requests that change the clan wait in `queued`. */
  let busy = false;
  const queued: HostRequest[] = [];

  let lastView = 0;
  /** With turbo there are many generations: the view is sent at most 10 times per second. */
  const sendView = (force = true): void => {
    const now = Date.now();
    if (!clan || (!force && now - lastView < 100)) return;
    lastView = now;
    post({ type: 'view', view: clanView(clan, knowledge), paused, turbo, gensPerSecond });
  };
  const save = (): void => {
    if (!clan) return;
    try {
      saveClan(clan, savePath);
      lastSave = clan.generation;
    } catch (error) {
      post({ type: 'error', message: `Save failed: ${error instanceof Error ? error.message : String(error)}` });
    }
  };

  const schedule = (delay: number): void => {
    if (timer) clearTimeout(timer);
    timer = setTimeout(loop, delay);
  };

  async function loop(): Promise<void> {
    timer = null;
    if (!clan || paused || busy) return;
    busy = true;
    try {
      await generation(clan);
    } finally {
      busy = false;
      // what the screen asked for during the generation, in order, as if it had arrived just after it
      while (queued.length > 0) handle(queued.shift()!);
    }
  }

  async function generation(clan: Clan): Promise<void> {
    const t0 = Date.now();
    try {
      if (pool) await clan.stepWith(pool);
      else clan.step();
    } catch (error) {
      post({ type: 'error', message: error instanceof Error ? error.message : String(error) });
      return;
    }
    gensDone += 1;
    // the council: judge the running purchase, maybe buy the next one
    const council = councilTurn(clan, knowledge);
    if (council.learned) {
      try {
        saveKnowledge(knowledge, knowledgeFile);
      } catch (error) {
        post({ type: 'error', message: `Could not save the council's knowledge: ${error instanceof Error ? error.message : String(error)}` });
      }
    }
    if (council.bought) save();
    // auto descent: as soon as skill and gold are enough, the clan descends by itself
    if (clan.autoDescend && clan.gate().ready && clan.descend()) {
      save();
      post({ type: 'message', text: `the clan descends to level ${clan.frontier}!`, bad: false });
    }
    const now = Date.now();
    if (now - rateStart >= 2000) {
      gensPerSecond = (gensDone * 1000) / (now - rateStart);
      gensDone = 0;
      rateStart = now;
    }
    if (clan.generation - lastSave >= AUTOSAVE_EVERY) save();
    sendView(!turbo);
    const spent = Date.now() - t0;
    schedule(turbo ? 0 : Math.max(0, 1000 / PACE - spent));
  }

  function handle(message: HostRequest): void {
    switch (message.type) {
      case 'start': {
        savePath = message.savePath;
        knowledgeFile = knowledgePath(savePath);
        if (message.forget) {
          // the old experience is not deleted: it is kept aside as knowledge.json.bak
          try {
            const kept = forgetKnowledge(knowledgeFile);
            if (kept) post({ type: 'message', text: `the council forgets: its old experience is kept in ${kept}`, bad: false });
          } catch (error) {
            post({ type: 'error', message: `Could not set the council's experience aside: ${error instanceof Error ? error.message : String(error)}` });
          }
        }
        try {
          knowledge = loadKnowledge(knowledgeFile);
        } catch (error) {
          knowledge = emptyKnowledge();
          post({ type: 'message', text: `council knowledge not readable, starting fresh: ${error instanceof Error ? error.message : String(error)}`, bad: true });
        }
        try {
          const loaded = message.fresh ? null : loadClan(savePath);
          clan = loaded ?? Clan.create(message.seed);
          if (loaded) {
            loaded.event('info', `The clan resumes work: generation ${loaded.generation}, level ${loaded.frontier}.`);
          }
          clan.event('info', experienceLine(knowledge, !loaded));
          if (message.workers && message.workers > 0 && !pool) pool = new WorkerPool(message.workers);
          lastSave = clan.generation;
          save();
          sendView();
          schedule(0);
        } catch (error) {
          post({ type: 'error', message: `Cannot load ${savePath}: ${error instanceof Error ? error.message : String(error)}` });
        }
        break;
      }
      case 'pause':
        paused = message.paused;
        if (!paused) schedule(0);
        sendView();
        break;
      case 'auto':
        if (!clan) return;
        clan.autoDescend = message.on;
        post({ type: 'message', text: message.on ? 'auto descent: the clan descends as soon as it is ready' : 'manual descent: press d when you want to descend', bad: false });
        save();
        sendView();
        break;
      case 'autoShop':
        if (!clan) return;
        clan.autoShop = message.on;
        post({ type: 'message', text: message.on ? 'the council buys on its own' : 'the council stops buying: the shop is yours', bad: false });
        save();
        sendView();
        break;
      case 'turbo':
        turbo = message.on;
        sendView();
        break;
      case 'buy': {
        if (!clan) return;
        const result = clan.buy(message.id);
        post({ type: 'message', text: result.message, bad: !result.ok });
        if (result.ok) save();
        sendView();
        break;
      }
      case 'descend': {
        if (!clan) return;
        const gate = clan.gate();
        if (clan.descend()) {
          save();
          post({ type: 'message', text: `descending to level ${clan.frontier}!`, bad: false });
        } else {
          const missing = !gate.skillOk ? `the exam must reach ${Math.round(gate.required * 100)}%` : `${Math.ceil(gate.cost - gate.gold)} ♦ needed`;
          post({ type: 'message', text: `not yet: ${missing}`, bad: true });
        }
        sendView();
        break;
      }
      case 'lesson': {
        if (!clan) return;
        try {
          const result = clan.teach(message.demos);
          post({ type: 'message', text: `lesson: ${result.name} repeats your choices ${Math.round(result.accuracy * 100)}% of the time`, bad: false });
          save();
        } catch (error) {
          post({ type: 'message', text: error instanceof Error ? error.message : String(error), bad: true });
        }
        sendView();
        break;
      }
      case 'save':
        save();
        post({ type: 'saved', path: savePath });
        break;
      case 'stop':
        paused = true;
        if (timer) clearTimeout(timer);
        timer = null;
        void pool?.close();
        pool = null;
        break;
    }
  }

  return (message) => {
    if (busy && message.type !== 'pause' && message.type !== 'turbo') queued.push(message);
    else handle(message);
  };
}

