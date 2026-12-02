/**
 * The clan: the persistent population of the infinite mine (DESIGN.md §11.3–11.7).
 *
 * One clan generation:
 *   1. each dwarf plays the training variants of the frontier level, plus a
 *      review one from a level already passed (so as not to forget);
 *   2. fitness: the ladder first of all, then how close it got, then gold;
 *   3. the clan hands in the gold of its best (the income, with a depth
 *      bonus);
 *   4. every few generations, the **exam**: the top 10 on never-seen variants;
 *   5. elitism, tournament, crossover, mutation: the next generation. The
 *      children take the lineage of the first parent.
 *
 * To descend you need skill (the exam arrival rate) and gold. The clan knows
 * nothing about files or screens: it saves itself to a JSON object
 * (`toJSON`/`fromJSON`) and tells what happens in the chronicle.
 */

import { ACTIONS } from '../config.ts';
import { mutateInPlace, tournamentSelect, uniformCrossover } from '../evo/operators.ts';
import { argmax } from '../nn/math.ts';
import { createNetwork, decode, encode, forward, parameterCount, type NetworkShape } from '../nn/network.ts';
import { accumulateGradients, applyGradients, backward, softmaxCrossEntropy, zeroGradients } from '../nn/train.ts';
import { deriveSeed, Rng, type RngState } from '../rng.ts';
import { addHiddenLayer, addHiddenNeurons, delveShape, geneScales, hiddenOf, layerScalesAfterNewLayer, unitScales, type LayerScale, inputsOf, LEGACY_INPUT_LABELS, migrateInputs } from './grow.ts';
import { DELVE_INPUTS, DELVE_LABELS } from './senses.ts';
import { generateLevel, MECHANIC_FROM, type Level, type VariantKind } from './levels.ts';
import { childName, dwarfName, founderLineage } from './names.ts';
import type { RunResult } from './run.ts';
import { LocalEvaluator, playGame, type AsyncEvaluator, type BatchOutcomes, type Evaluator, type LevelKey, type PlayBatch, type PlayContext } from './evaluate.ts';
import type { Trial } from './council.ts';
import { NO_UPGRADES, price, shopItem, withPurchase, type ItemId, type Upgrades } from './shop.ts';

export const CLAN_RULES = {
  POPULATION: 100,
  /** Extra dwarves for each "+20 dwarves" purchase. */
  POPULATION_STEP: 20,
  ELITE: 5,
  TOURNAMENT_K: 4,
  MUT_RATE: 0.05,
  MUT_SIGMA: 0.2,
  HIDDEN: 12,
  NEURONS_STEP: 4,
  TRAIN_MAPS: 3,
  /** Training variants per level, used in rotation. */
  TRAIN_POOL: 64,
  EXAM_EVERY: 5,
  EXAM_TOP: 10,
  /** 16, not 8: with 8 fixed maps one level's exam could be easy and the next hard by chance (§11.16). */
  EXAM_VARIANTS: 16,
  /**
   * The descent is decided on the mean of the last EXAM_WINDOW exams of the
   * level, not on one. Each exam has new maps, and on the deep levels one
   * exam swung by ±20 points around the clan's real rate: levels opened on
   * the first lucky exam, and a wall was luck, not learning (§11.16).
   */
  EXAM_WINDOW: 4,
  /**
   * The income: for the best INCOME_TOP, the average gold per map plus
   * ARRIVAL_GOLD for each arrival at the ladder (a skilled clan brings more
   * gold to the surface), with a depth bonus.
   */
  INCOME_TOP: 10,
  ARRIVAL_GOLD: 2,
  DEPTH_BONUS: 0.15,
  INCOME_SCALE: 1.5,
  /** A lesson replaces the worst with the student and mutated copies of it. */
  LESSON_COPIES: 10,
  /** Generations stuck on a level after which the chronicle suggests a purchase. */
  HINT_AFTER: 200,
  HISTORY_MAX: 4000,
  CHRONICLE_MAX: 200,
} as const;

/**
 * The highest requirement. A well-trained, fully equipped clan should reach
 * about 60% on the deep levels; the requirement stays below that with a
 * margin, so a good clan passes and the exam's noise doesn't decide (§11.16).
 */
export const MAX_REQUIRED_RATE = 0.45;

/** Exam arrival rate needed to open the level after `level` (§11.5): from 30%, 2.5 points per level, up to MAX_REQUIRED_RATE. */
export function requiredRate(level: number): number {
  return Math.min(MAX_REQUIRED_RATE, 0.3 + 0.025 * (level - 1));
}

/** Attempts at each exam: the best EXAM_TOP dwarves on EXAM_VARIANTS maps. */
export const EXAM_ATTEMPTS = CLAN_RULES.EXAM_TOP * CLAN_RULES.EXAM_VARIANTS;

/** How many exam attempts must reach the ladder to open the level after `level`. */
export function examNeeded(level: number): number {
  return Math.ceil(requiredRate(level) * EXAM_ATTEMPTS - 1e-9);
}

/**
 * Gold needed to open the level after `level` (§11.5). It grows like the
 * income's depth bonus, so the generations of income a descent costs stay
 * the same at every depth: gold is a light brake, never a wall (§11.16).
 * At 50 · (…) the clan waited for its gold on 636 of 864 levels: the gold,
 * not the skill, set the pace; 25 makes it a brake again.
 */
export function levelCost(level: number): number {
  return Math.round(25 * (1 + CLAN_RULES.DEPTH_BONUS * (level - 1)));
}

export interface Member {
  genome: Float64Array;
  /** The given name ("Nori"); for the founders it is the same as the lineage. */
  readonly given: string;
  readonly lineage: string;
  /** Generations since the lineage was founded. */
  readonly numeral: number;
  fitness: number;
  /** Training maps on which it reached the ladder (last evaluation). */
  arrivals: number;
  /** Average gold per map (last evaluation). */
  gold: number;
}

/** What `scoreTraining` leaves for `finishGeneration`. */
interface TrainingRound {
  readonly best: Member;
  readonly mean: number;
  readonly arrive: number;
  readonly income: number;
  readonly frontierRuns: number;
  readonly ends: Record<'arrived' | 'energy' | 'drowned' | 'collapse' | 'timeout', number>;
}

export function memberName(m: Pick<Member, 'given' | 'lineage'>): string {
  return dwarfName(m.given, m.lineage);
}

export interface ExamResult {
  readonly level: number;
  readonly generation: number;
  /** Fraction of the attempts (EXAM_TOP dwarves × EXAM_VARIANTS variants) that reached the ladder. */
  readonly rate: number;
  readonly champion: { readonly name: string; readonly genome: number[]; readonly hidden: number[]; readonly arrivals: number };
}

export interface HistoryPoint {
  readonly g: number;
  readonly level: number;
  readonly best: number;
  readonly mean: number;
  /** Fraction of the training runs (on the frontier level) that reached the ladder. */
  readonly arrive: number;
  readonly income: number;
  readonly exam?: number;
  /** How the training runs on the frontier level ended (fractions). Missing in the first saves. */
  readonly outcomes?: Outcomes;
}

/** How games end: at the ladder, or dead of one of the three causes, or still wandering at MAX_TICKS. */
export interface Outcomes {
  readonly arrived: number;
  readonly energy: number;
  readonly drowned: number;
  readonly collapse: number;
  readonly timeout: number;
}

export const NO_OUTCOMES: Outcomes = { arrived: 0, energy: 0, drowned: 0, collapse: 0, timeout: 0 };

/** The champion of the clan when it arrived at a level: the "before" of the before/after race. */
export interface LevelStart {
  readonly level: number;
  readonly generation: number;
  readonly name: string;
  readonly genome: number[];
  readonly hidden: number[];
}

/**
 * Average outcomes over a stretch of history (points without outcomes are
 * skipped). Used by the panel ("then → now") and by the learned milestones.
 */
export function averageOutcomes(points: readonly HistoryPoint[]): Outcomes | null {
  const withOutcomes = points.filter((p) => p.outcomes);
  if (withOutcomes.length === 0) return null;
  const sum = (key: keyof Outcomes): number => withOutcomes.reduce((s, p) => s + p.outcomes![key], 0) / withOutcomes.length;
  return { arrived: sum('arrived'), energy: sum('energy'), drowned: sum('drowned'), collapse: sum('collapse'), timeout: sum('timeout') };
}

/** Generations averaged for "then" (the first ones on a level) and "now" (the last ones). */
export const OUTCOME_WINDOW = 10;

/**
 * What the clan has learned between "then" and "now". The outcomes are the
 * average of the whole clan, newborn mutants included, so the changes are
 * smaller than at the exam (which looks at the best 10): measured on a real
 * run, level 1 went from 4% to 29% arrivals, level 5 from 20% to 37%.
 *   - arrivals: at least +15 points and at least 1.5 times as many;
 *   - a cause of death: it was at least 10% and it has at least halved.
 */
export function learnedSignals(then: Outcomes, now: Outcomes): Record<'arrived' | 'energy' | 'drowned' | 'collapse', boolean> {
  const dropped = (a: number, b: number): boolean => a >= 0.1 && b <= a / 2;
  return {
    arrived: now.arrived - then.arrived >= 0.15 && now.arrived >= 1.5 * then.arrived,
    energy: dropped(then.energy, now.energy),
    drowned: dropped(then.drowned, now.drowned),
    collapse: dropped(then.collapse, now.collapse),
  };
}

export type EventKind = 'ladder' | 'exam' | 'level' | 'shop' | 'lineage' | 'lesson' | 'learned' | 'info';

export interface ChronicleEvent {
  readonly g: number;
  readonly level: number;
  readonly kind: EventKind;
  readonly text: string;
}

export interface HallEntry {
  readonly level: number;
  readonly generation: number;
  readonly name: string;
  readonly genome: number[];
  readonly hidden: number[];
  readonly examRate: number;
}

export interface Gate {
  readonly level: number;
  readonly required: number;
  /** Mean of the frontier's last EXAM_WINDOW exams; null until there are that many. */
  readonly rate: number | null;
  /** How many of the window's exams the frontier has had (0 to EXAM_WINDOW). */
  readonly exams: number;
  readonly cost: number;
  readonly gold: number;
  readonly skillOk: boolean;
  readonly goldOk: boolean;
  readonly ready: boolean;
}

export interface GenerationReport {
  readonly generation: number;
  readonly level: number;
  readonly best: number;
  readonly mean: number;
  readonly arrive: number;
  readonly income: number;
  readonly exam: ExamResult | null;
  readonly events: readonly ChronicleEvent[];
}

export interface Demo {
  readonly input: ArrayLike<number>;
  readonly action: number;
}

// ---------------------------------------------------------------------------
// Saving
// ---------------------------------------------------------------------------

export const CLAN_FORMAT = 'deep-delve-clan';
export const CLAN_VERSION = 1;

export interface ClanSave {
  readonly format: typeof CLAN_FORMAT;
  readonly version: number;
  readonly seed: number;
  readonly generation: number;
  readonly frontier: number;
  readonly gold: number;
  readonly totalGold: number;
  readonly upgrades: Upgrades;
  readonly hidden: number[];
  /** Labels of the brain inputs (to convert saves when the senses change). Missing in the first saves. */
  readonly inputs?: readonly string[];
  readonly members: ReadonlyArray<{ readonly genome: string; readonly given?: string; readonly lineage: string; readonly numeral: number }>;
  readonly exam: ExamResult | null;
  /** The last exams' rates, for the mean the descent is decided on. Missing in older saves. */
  readonly recentExams?: ReadonlyArray<{ readonly level: number; readonly rate: number }>;
  readonly bestExam: Record<string, number>;
  readonly firstArrival: number[];
  readonly gateAnnounced: number[];
  readonly levelSince?: number;
  readonly hinted?: number[];
  readonly autoDescend?: boolean;
  readonly autoShop?: boolean;
  readonly layerScales?: LayerScale[];
  readonly trial?: Trial | null;
  readonly learned?: string[];
  readonly levelStart?: LevelStart | null;
  readonly dominant: string | null;
  readonly history: HistoryPoint[];
  readonly chronicle: ChronicleEvent[];
  readonly hall: HallEntry[];
  readonly rng: RngState;
}

/** Float64Array ↔ base64: the save stays exact and half the size of plain-text numbers. */
export function genomeToBase64(genome: Float64Array): string {
  const bytes = new Uint8Array(genome.buffer, genome.byteOffset, genome.byteLength);
  return Buffer.from(bytes).toString('base64');
}

export function genomeFromBase64(text: string): Float64Array {
  const bytes = Buffer.from(text, 'base64');
  const copy = new Uint8Array(bytes.length);
  copy.set(bytes);
  return new Float64Array(copy.buffer);
}

// ---------------------------------------------------------------------------

export class Clan {
  readonly seed: number;
  generation = 0;
  frontier = 1;
  gold = 0;
  totalGold = 0;
  upgrades: Upgrades = NO_UPGRADES;
  /** The clan descends by itself as soon as the requirement is met (can be switched off to shop first). */
  autoDescend = true;
  /** The council buys from the shop on its own (src/delve/council.ts). */
  autoShop = true;
  /** The scale each weight layer mutates on (see `layerScalesAfterNewLayer`). */
  layerScales: LayerScale[] = [];
  private mutationScale: Float64Array | null = null;
  /** The purchase the council is judging, if any. */
  trial: Trial | null = null;
  shape: NetworkShape;
  members: Member[];
  exam: ExamResult | null = null;
  /** The last EXAM_WINDOW exams (any level: only the frontier's count). */
  private recentExams: Array<{ level: number; rate: number }> = [];
  history: HistoryPoint[] = [];
  chronicle: ChronicleEvent[] = [];
  hall: HallEntry[] = [];
  private bestExam = new Map<number, number>();
  private firstArrival = new Set<number>();
  private gateAnnounced = new Set<number>();
  /** Generation in which the clan reached the frontier level. */
  private levelSince = 0;
  private hinted = new Set<number>();
  /** Milestones already told in the chronicle ("level:what"). */
  private learned = new Set<string>();
  /** The champion when the clan arrived at the frontier level (the "before" of the before/after race). */
  levelStart: LevelStart | null = null;
  private dominant: string | null = null;
  private rng: Rng;
  private readonly levels = new Map<string, Level>();
  private pending: ChronicleEvent[] = [];
  /** Plays the games in this thread (the reference for the parallel evaluators). */
  private readonly local: Evaluator = new LocalEvaluator((key) => this.level(key.level, key.kind, key.variant));
  /** The generation between its training games and its exam (see `step`). */
  private round: TrainingRound | null = null;

  private constructor(seed: number, rng: Rng, shape: NetworkShape, members: Member[]) {
    this.seed = seed;
    this.rng = rng;
    this.shape = shape;
    this.members = members;
    this.layerScales = unitScales(shape);
  }

  /** A new clan: 100 founders with random brains, each the founder of a lineage. */
  static create(seed: number): Clan {
    const rng = new Rng(deriveSeed(seed, 'clan'));
    const shape = delveShape([CLAN_RULES.HIDDEN]);
    const members = Array.from({ length: CLAN_RULES.POPULATION }, (_, i): Member => ({
      genome: encode(createNetwork(shape, rng)),
      given: founderLineage(i),
      lineage: founderLineage(i),
      numeral: 1,
      fitness: 0,
      arrivals: 0,
      gold: 0,
    }));
    const clan = new Clan(seed, rng, shape, members);
    clan.markLevelStart();
    clan.event('info', `The clan is born: ${members.length} dwarves at the mouth of the mine.`);
    return clan;
  }

  static fromJSON(data: unknown): Clan {
    const save = data as Partial<ClanSave>;
    if (!save || save.format !== CLAN_FORMAT) throw new Error('Not a clan save');
    if (save.version !== CLAN_VERSION) throw new Error(`Unsupported save version ${String(save.version)}`);
    const shape = delveShape(save.hidden!);
    const expected = parameterCount(shape);
    // a save from an older version may have fewer senses: bring genomes to today's inputs
    const upgrade = (genome: ArrayLike<number>, hidden: readonly number[]): Float64Array => {
      if (genome.length === parameterCount(delveShape(hidden))) return Float64Array.from(genome);
      const oldLabels = save.inputs ?? LEGACY_INPUT_LABELS;
      if (inputsOf(genome.length, hidden) !== oldLabels.length) {
        throw new Error(`the save's brains have ${inputsOf(genome.length, hidden)} inputs and can't be converted to today's ${DELVE_INPUTS}`);
      }
      return migrateInputs(genome, hidden, oldLabels);
    };
    const members = save.members!.map((m): Member => {
      const genome = upgrade(genomeFromBase64(m.genome), save.hidden!);
      if (genome.length !== expected) throw new Error('Corrupted save: a genome has the wrong length');
      return { genome, given: m.given ?? m.lineage, lineage: m.lineage, numeral: m.numeral, fitness: 0, arrivals: 0, gold: 0 };
    });
    const clan = new Clan(save.seed!, Rng.fromState(save.rng!), shape, members);
    clan.generation = save.generation!;
    clan.frontier = save.frontier!;
    clan.gold = save.gold!;
    clan.totalGold = save.totalGold!;
    clan.upgrades = { ...NO_UPGRADES, ...save.upgrades };
    clan.exam = save.exam ? { ...save.exam, champion: { ...save.exam.champion, genome: Array.from(upgrade(save.exam.champion.genome, save.exam.champion.hidden)) } } : null;
    // older saves knew one exam: it counts as the first of the window
    clan.recentExams = save.recentExams ? save.recentExams.map((e) => ({ ...e })) : save.exam ? [{ level: save.exam.level, rate: save.exam.rate }] : [];
    clan.bestExam = new Map(Object.entries(save.bestExam ?? {}).map(([k, v]) => [Number(k), v]));
    clan.firstArrival = new Set(save.firstArrival ?? []);
    clan.gateAnnounced = new Set(save.gateAnnounced ?? []);
    clan.levelSince = save.levelSince ?? save.generation!;
    clan.hinted = new Set(save.hinted ?? []);
    clan.autoDescend = save.autoDescend ?? true;
    clan.autoShop = save.autoShop ?? true;
    // saves from before the layer scales: a second layer was added with LAYER_SCALE
    clan.layerScales = save.layerScales ?? (save.hidden!.length === 2 ? layerScalesAfterNewLayer(unitScales(delveShape(save.hidden!.slice(0, 1)))) : unitScales(shape));
    clan.mutationScale = null;
    clan.trial = save.trial ?? null;
    clan.learned = new Set(save.learned ?? []);
    clan.levelStart = save.levelStart ? { ...save.levelStart, genome: Array.from(upgrade(save.levelStart.genome, save.levelStart.hidden)) } : null;
    clan.dominant = save.dominant ?? null;
    clan.history = save.history ?? [];
    clan.chronicle = save.chronicle ?? [];
    clan.hall = (save.hall ?? []).map((e) => ({ ...e, genome: Array.from(upgrade(e.genome, e.hidden)) }));
    return clan;
  }

  toJSON(): ClanSave {
    return {
      format: CLAN_FORMAT,
      version: CLAN_VERSION,
      seed: this.seed,
      generation: this.generation,
      frontier: this.frontier,
      gold: this.gold,
      totalGold: this.totalGold,
      upgrades: this.upgrades,
      hidden: hiddenOf(this.shape),
      inputs: [...DELVE_LABELS],
      members: this.members.map((m) => ({ genome: genomeToBase64(m.genome), given: m.given, lineage: m.lineage, numeral: m.numeral })),
      exam: this.exam,
      recentExams: this.recentExams,
      bestExam: Object.fromEntries(this.bestExam),
      firstArrival: [...this.firstArrival],
      gateAnnounced: [...this.gateAnnounced],
      levelSince: this.levelSince,
      hinted: [...this.hinted],
      autoDescend: this.autoDescend,
      autoShop: this.autoShop,
      layerScales: this.layerScales,
      trial: this.trial,
      learned: [...this.learned],
      levelStart: this.levelStart,
      dominant: this.dominant,
      history: this.history,
      chronicle: this.chronicle,
      hall: this.hall,
      rng: this.rng.getState(),
    };
  }

  // -------------------------------------------------------------------------
  // Levels and runs
  // -------------------------------------------------------------------------

  /** A variant of a level (with a small cache: generating one costs a couple of milliseconds). */
  level(level: number, kind: VariantKind, variant: number): Level {
    const key = `${level}:${kind}:${variant}`;
    let found = this.levels.get(key);
    if (!found) {
      found = generateLevel(this.seed, level, kind, variant);
      if (this.levels.size >= 400) this.levels.delete(this.levels.keys().next().value!);
      this.levels.set(key, found);
    }
    return found;
  }

  get trainMapCount(): number {
    return CLAN_RULES.TRAIN_MAPS + this.upgrades.maps;
  }

  get populationTarget(): number {
    return CLAN_RULES.POPULATION + CLAN_RULES.POPULATION_STEP * this.upgrades.clan;
  }

  /** The training maps of the current generation: rotating variants of the frontier, plus a review. */
  trainLevelKeys(generation = this.generation): LevelKey[] {
    const count = this.trainMapCount;
    const frontierMaps = this.frontier > 1 ? count - 1 : count;
    const keys: LevelKey[] = [];
    for (let i = 0; i < frontierMaps; i += 1) {
      keys.push({ level: this.frontier, kind: 'train', variant: (generation * count + i) % CLAN_RULES.TRAIN_POOL });
    }
    if (this.frontier > 1) {
      const review = 1 + (deriveSeed(this.seed, 'review', generation) % (this.frontier - 1));
      keys.push({ level: review, kind: 'train', variant: deriveSeed(this.seed, 'review-variant', generation) % CLAN_RULES.TRAIN_POOL });
    }
    return keys;
  }

  trainLevels(generation = this.generation): Level[] {
    return this.trainLevelKeys(generation).map((k) => this.level(k.level, k.kind, k.variant));
  }

  /** A run of a genome (of the current shape) on a variant, with the clan's senses and tools. */
  play(genome: ArrayLike<number>, level: Level, shape: NetworkShape = this.shape): RunResult {
    return playGame(genome, shape, this.upgrades, level);
  }

  // -------------------------------------------------------------------------
  // One generation
  // -------------------------------------------------------------------------

  /**
   * One generation, with its games played in this thread. A generation has
   * two rounds of games: first every dwarf on the training maps, then (every
   * EXAM_EVERY generations) the exam of the best, who are known only once the
   * training is scored. The three phases below let an evaluator in other
   * threads play each round; the result is the same as here.
   */
  step(): GenerationReport {
    const training = this.trainingBatch();
    const exam = this.scoreTraining(this.local.evaluate(training));
    return this.finishGeneration(exam ? this.local.evaluate(exam) : null);
  }

  /**
   * One generation with its games played by `evaluator` (the worker pool).
   * Same phases as `step`, so the same result. Nothing else may touch the
   * clan while it waits: the host queues the screen's requests until the
   * generation is over.
   */
  async stepWith(evaluator: AsyncEvaluator): Promise<GenerationReport> {
    const exam = this.scoreTraining(await evaluator.evaluate(this.trainingBatch()));
    return this.finishGeneration(exam ? await evaluator.evaluate(exam) : null);
  }

  /** Phase 1: the training games of this generation. */
  trainingBatch(): PlayBatch {
    return { context: this.playContext(), genomes: this.members.map((m) => m.genome), levels: this.trainLevelKeys() };
  }

  /**
   * Phase 2: fitness, ranking and income from the training games (in the
   * order of `trainingBatch`). Returns the exam's games if this generation
   * has an exam, otherwise null.
   */
  scoreTraining(outcomes: BatchOutcomes): PlayBatch | null {
    const levels = this.trainLevelKeys();
    let frontierRuns = 0;
    let frontierArrivals = 0;
    const ends = { arrived: 0, energy: 0, drowned: 0, collapse: 0, timeout: 0 };
    this.members.forEach((member, m) => {
      let fitness = 0;
      let arrivals = 0;
      let gold = 0;
      levels.forEach((level, l) => {
        const r = outcomes[m]![l]!;
        fitness += r.fitness;
        gold += r.gold;
        if (level.level === this.frontier) {
          frontierRuns += 1;
          ends[r.arrived ? 'arrived' : (r.deathCause ?? 'timeout')] += 1;
          if (r.arrived) {
            arrivals += 1;
            frontierArrivals += 1;
          }
        }
      });
      member.fitness = fitness / levels.length;
      member.arrivals = arrivals;
      member.gold = gold / levels.length;
    });
    // stable sort: on equal fitness the elite stay in front
    this.members = this.members
      .map((m, i) => ({ m, i }))
      .sort((a, b) => b.m.fitness - a.m.fitness || a.i - b.i)
      .map(({ m }) => m);

    const best = this.members[0]!;
    const mean = this.members.reduce((s, m) => s + m.fitness, 0) / this.members.length;
    const arrive = frontierRuns > 0 ? frontierArrivals / frontierRuns : 0;
    const top = this.members.slice(0, CLAN_RULES.INCOME_TOP);
    const perMap = top.reduce((s, m) => s + m.gold + (CLAN_RULES.ARRIVAL_GOLD * m.arrivals) / levels.length, 0) / top.length;
    const income = perMap * (1 + CLAN_RULES.DEPTH_BONUS * (this.frontier - 1)) * CLAN_RULES.INCOME_SCALE;
    this.gold += income;
    this.totalGold += income;

    if (frontierArrivals > 0 && !this.firstArrival.has(this.frontier)) {
      this.firstArrival.add(this.frontier);
      const first = this.members.find((m) => m.arrivals > 0) ?? best;
      this.event('ladder', `${memberName(first)} is the first of the clan to reach the ladder of level ${this.frontier}.`);
    }

    this.round = { best, mean, arrive, income, frontierRuns, ends };
    return (this.generation + 1) % CLAN_RULES.EXAM_EVERY === 0 ? this.examBatch() : null;
  }

  /** Phase 3: the exam (if there was one), the chronicle, the history and the next generation. */
  finishGeneration(examOutcomes: BatchOutcomes | null): GenerationReport {
    const round = this.round;
    if (!round) throw new Error('finishGeneration before scoreTraining');
    this.round = null;
    const { best, mean, arrive, income, frontierRuns, ends } = round;
    const exam = examOutcomes ? this.applyExam(examOutcomes) : null;
    this.lineageEvents();
    this.hintEvents();

    const runs = Math.max(1, frontierRuns);
    const outcomes: Outcomes = {
      arrived: ends.arrived / runs,
      energy: ends.energy / runs,
      drowned: ends.drowned / runs,
      collapse: ends.collapse / runs,
      timeout: ends.timeout / runs,
    };
    const point: HistoryPoint = { g: this.generation, level: this.frontier, best: best.fitness, mean, arrive, income, outcomes, ...(exam ? { exam: exam.rate } : {}) };
    this.history.push(point);
    if (this.history.length > CLAN_RULES.HISTORY_MAX) {
      // keep all of the recent part and one point in two of the old one
      const half = Math.floor(CLAN_RULES.HISTORY_MAX / 2);
      this.history = [...this.history.slice(0, half).filter((_, i) => i % 2 === 0), ...this.history.slice(half)];
    }
    this.learnedEvents();

    const report: GenerationReport = { generation: this.generation, level: this.frontier, best: best.fitness, mean, arrive, income, exam, events: this.pending };
    this.pending = [];
    this.breed();
    return report;
  }

  /** The exam: the best on exam variants never seen in training (§11.5). */
  examine(): ExamResult {
    return this.applyExam(this.local.evaluate(this.examBatch()));
  }

  /**
   * The exam's games: the best EXAM_TOP on EXAM_VARIANTS exam variants of the
   * frontier, **new ones at every exam** (numbered from the generation, so
   * nothing to save). With the same 16 maps at every exam, a level whose maps
   * happened to be hard was a wall forever: measured, a clan that passed the
   * 20 levels before it in 4 generations each stayed 9300 generations on one
   * with the same parameters (§11.16). New maps each time measure the skill,
   * not the luck of one set.
   */
  examBatch(): PlayBatch {
    const round = Math.floor(this.generation / CLAN_RULES.EXAM_EVERY);
    const levels: LevelKey[] = [];
    for (let v = 0; v < CLAN_RULES.EXAM_VARIANTS; v += 1) levels.push({ level: this.frontier, kind: 'exam', variant: round * CLAN_RULES.EXAM_VARIANTS + v });
    return { context: this.playContext(), genomes: this.members.slice(0, CLAN_RULES.EXAM_TOP).map((m) => m.genome), levels };
  }

  /** Scores the exam from its games (in the order of `examBatch`). */
  applyExam(outcomes: BatchOutcomes): ExamResult {
    const top = this.members.slice(0, CLAN_RULES.EXAM_TOP);
    let arrivals = 0;
    let champion = top[0]!;
    let championArrivals = -1;
    for (const [m, member] of top.entries()) {
      const mine = outcomes[m]!.filter((o) => o.arrived).length;
      arrivals += mine;
      if (mine > championArrivals) {
        champion = member;
        championArrivals = mine;
      }
    }
    const rate = arrivals / (top.length * CLAN_RULES.EXAM_VARIANTS);
    const exam: ExamResult = {
      level: this.frontier,
      generation: this.generation,
      rate,
      champion: { name: memberName(champion), genome: Array.from(champion.genome), hidden: hiddenOf(this.shape), arrivals: championArrivals },
    };
    this.exam = exam;
    this.recentExams = [...this.recentExams, { level: this.frontier, rate }].slice(-CLAN_RULES.EXAM_WINDOW);

    const previous = this.bestExam.get(this.frontier) ?? 0;
    if (rate > previous) {
      this.bestExam.set(this.frontier, rate);
      // only a jump of at least 10 points is told, so as not to flood the chronicle
      if (Math.floor(rate * 10) > Math.floor(previous * 10)) {
        const total = top.length * CLAN_RULES.EXAM_VARIANTS;
        this.event('exam', `Level ${this.frontier} exam: ${arrivals} of ${total} attempts reach the ladder (${examNeeded(this.frontier)} needed).`);
      }
    }
    const gate = this.gate();
    if (gate.skillOk && !this.gateAnnounced.has(this.frontier)) {
      this.gateAnnounced.add(this.frontier);
      this.event(
        'exam',
        gate.goldOk
          ? `The clan is ready to descend to level ${this.frontier + 1}.`
          : `The clan is skilled enough for level ${this.frontier + 1}: ${Math.ceil(gate.cost - gate.gold)} ♦ short for the winch.`,
      );
    }
    return exam;
  }

  private playContext(): PlayContext {
    return { seed: this.seed, shape: this.shape, upgrades: this.upgrades };
  }

  /** The frontier's last exams, oldest first (at most EXAM_WINDOW). */
  frontierExams(): number[] {
    return this.recentExams.filter((e) => e.level === this.frontier).map((e) => e.rate);
  }

  /**
   * To descend: the mean of the frontier's last EXAM_WINDOW exams must reach
   * the requirement (null until there are that many), and the gold the cost.
   */
  gate(): Gate {
    const required = requiredRate(this.frontier);
    const exams = this.frontierExams();
    const rate = exams.length >= CLAN_RULES.EXAM_WINDOW ? exams.reduce((a, b) => a + b, 0) / exams.length : null;
    const cost = levelCost(this.frontier);
    const skillOk = rate !== null && rate >= required;
    const goldOk = this.gold >= cost;
    return { level: this.frontier, required, rate, exams: exams.length, cost, gold: this.gold, skillOk, goldOk, ready: skillOk && goldOk };
  }

  /** Opens the next level, if the requirement is met. */
  descend(): boolean {
    const gate = this.gate();
    if (!gate.ready || !this.exam) return false;
    this.gold -= gate.cost;
    this.hall.push({
      level: this.frontier,
      generation: this.generation,
      name: this.exam.champion.name,
      genome: this.exam.champion.genome,
      hidden: this.exam.champion.hidden,
      examRate: gate.rate ?? this.exam.rate,
    });
    this.frontier += 1;
    this.exam = null;
    this.levelSince = this.generation;
    this.markLevelStart();
    this.event('level', `The clan descends to level ${this.frontier}. ${this.hall.at(-1)!.name} enters the hall of fame.${newMechanicText(this.frontier)}`);
    return true;
  }

  /**
   * Puts the clan straight on `level`, for experiments on deep levels without
   * the whole descent (scripts/snapshot.ts, `npm run delve -- --level`). The
   * brains, purchases and gold stay; the exams start over on the new level,
   * and a purchase the council was judging is dropped (it was judged on
   * another level).
   */
  moveTo(level: number): void {
    if (!Number.isInteger(level) || level < 1) throw new RangeError(`The level must be a whole number from 1, not ${level}`);
    this.frontier = level;
    this.exam = null;
    this.recentExams = [];
    this.trial = null;
    this.levelSince = this.generation;
    this.markLevelStart();
    this.event('level', `The clan is moved to level ${level} for an experiment.`);
  }

  /** Forgets the clan's story (history, chronicle, hall of fame): a snapshot keeps only what plays. */
  forgetStory(): void {
    this.history = [];
    this.chronicle = [];
    this.hall = [];
    this.pending = [];
  }

  /** Buys an item from the shop. */
  /** Buys an item; `story` replaces the chronicle line (the council explains its choices). */
  buy(id: ItemId, story?: string): { ok: boolean; message: string } {
    const cost = price(this.upgrades, id);
    const item = shopItem(id);
    if (cost === null) return { ok: false, message: `${item.name}: already maxed out` };
    if (this.gold < cost) return { ok: false, message: `${item.name}: needs ${cost} ♦` };
    this.gold -= cost;
    this.upgrades = withPurchase(this.upgrades, id);
    if (id === 'neurons') {
      this.reshape((g, s) => addHiddenNeurons(g, s, CLAN_RULES.NEURONS_STEP, this.rng));
    } else if (id === 'layers') {
      this.reshape((g, s) => addHiddenLayer(g, s));
      this.layerScales = layerScalesAfterNewLayer(this.layerScales);
    } else if (id === 'clan') {
      // the new dwarves are mutated children of the best
      const target = this.populationTarget;
      const parents = this.members.slice(0, Math.max(1, CLAN_RULES.ELITE));
      while (this.members.length < target) {
        const parent = parents[this.members.length % parents.length]!;
        const genome = parent.genome.slice();
        mutateInPlace(genome, CLAN_RULES.MUT_RATE * 2, CLAN_RULES.MUT_SIGMA, this.rng, this.geneScale());
        this.members.push(this.child(genome, parent));
      }
    }
    this.event('shop', story ?? `Bought: ${item.name} (${cost} ♦). ${item.description[0]!.toUpperCase()}${item.description.slice(1)}.`);
    return { ok: true, message: `bought: ${item.name}` };
  }

  /** Per-gene mutation multipliers for the current shape (null when every layer is on scale 1). */
  private geneScale(): Float64Array | undefined {
    if (this.layerScales.every((s) => s.w === 1 && s.b === 1)) return undefined;
    this.mutationScale ??= geneScales(this.shape, this.layerScales);
    return this.mutationScale;
  }

  private reshape(grow: (genome: Float64Array, shape: NetworkShape) => { genome: Float64Array; shape: NetworkShape }): void {
    let shape = this.shape;
    for (const member of this.members) {
      const grown = grow(member.genome, this.shape);
      member.genome = grown.genome;
      shape = grown.shape;
    }
    this.shape = shape;
    this.mutationScale = null;
  }

  /**
   * A lesson (§11.6, school): the champion learns from the player's moves
   * (backprop with softmax cross-entropy, like the imitation of phase 5) and
   * the student joins the clan in place of the worst, with a few mutated
   * copies.
   */
  teach(demos: readonly Demo[], epochs = 40, learningRate = 0.05): { accuracy: number; name: string } {
    if (demos.length === 0) throw new Error('No moves to learn from');
    const champion = this.members[0]!;
    const net = decode(champion.genome, this.shape);
    const rng = new Rng(deriveSeed(this.seed, 'lesson', this.generation));
    for (let e = 0; e < epochs; e += 1) {
      const order = rng.shuffle(Array.from({ length: demos.length }, (_, i) => i));
      for (let start = 0; start < order.length; start += 32) {
        const batch = order.slice(start, start + 32);
        const total = zeroGradients(net.shape);
        for (const index of batch) {
          const demo = demos[index]!;
          const target = new Float64Array(ACTIONS.length);
          target[demo.action] = 1;
          accumulateGradients(total, backward(net, forward(net, demo.input), target, softmaxCrossEntropy), 1 / batch.length);
        }
        applyGradients(net, total, learningRate);
      }
    }
    const correct = demos.filter((d) => argmax(forward(net, d.input).output) === d.action).length;
    const genome = encode(net);
    const student = this.child(genome, champion);
    const copies = Math.min(CLAN_RULES.LESSON_COPIES, this.members.length - CLAN_RULES.ELITE);
    const newcomers: Member[] = [student];
    for (let i = 1; i < copies; i += 1) {
      const g = genome.slice();
      mutateInPlace(g, CLAN_RULES.MUT_RATE, CLAN_RULES.MUT_SIGMA, rng, this.geneScale());
      newcomers.push(this.child(g, champion));
    }
    this.members.splice(this.members.length - newcomers.length, newcomers.length, ...newcomers);
    const accuracy = correct / demos.length;
    this.event('lesson', `Lesson: ${memberName(student)} learned from your ${demos.length} moves (repeats your choice ${pct(accuracy)} of the time).`);
    return { accuracy, name: memberName(student) };
  }

  private breed(): void {
    const { ELITE, TOURNAMENT_K, MUT_RATE, MUT_SIGMA } = CLAN_RULES;
    const fitness = this.members.map((m) => m.fitness);
    const next: Member[] = [];
    for (let i = 0; i < Math.min(ELITE, this.members.length); i += 1) {
      const m = this.members[i]!;
      next.push({ ...m, genome: m.genome.slice() });
    }
    while (next.length < this.populationTarget) {
      const a = this.members[tournamentSelect(fitness, TOURNAMENT_K, this.rng)]!;
      const b = this.members[tournamentSelect(fitness, TOURNAMENT_K, this.rng)]!;
      const genome = uniformCrossover(a.genome, b.genome, this.rng);
      mutateInPlace(genome, MUT_RATE, MUT_SIGMA, this.rng, this.geneScale());
      next.push(this.child(genome, a));
    }
    this.members = next;
    this.generation += 1;
  }

  /** A new dwarf of `parent`'s lineage, with a given name of its own. */
  private child(genome: Float64Array, parent: Member): Member {
    const given = childName(parent.lineage, (n) => this.rng.int(0, n - 1));
    return { genome, given, lineage: parent.lineage, numeral: parent.numeral + 1, fitness: 0, arrivals: 0, gold: 0 };
  }

  /** A lineage that reaches more than half of the clan deserves a chronicle line. */
  private lineageEvents(): void {
    const counts = new Map<string, number>();
    for (const m of this.members) counts.set(m.lineage, (counts.get(m.lineage) ?? 0) + 1);
    const [lineage, count] = [...counts.entries()].sort((a, b) => b[1] - a[1])[0]!;
    if (count / this.members.length >= 0.5 && lineage !== this.dominant) {
      this.dominant = lineage;
      this.event('lineage', `The lineage of ${lineage} is now more than half of the clan (${count} dwarves out of ${this.members.length}).`);
    }
  }

  /** If the clan has been stuck on a level for a long time, the chronicle suggests what to buy. */
  private hintEvents(): void {
    if (this.autoShop) return; // the council buys on its own: no advice needed
    if (this.hinted.has(this.frontier) || this.generation - this.levelSince < CLAN_RULES.HINT_AFTER || this.gate().skillOk) return;
    this.hinted.add(this.frontier);
    const u = this.upgrades;
    const n = this.frontier;
    const suggestion =
      n >= 16 && !u.canary
        ? 'The clan dies in gas it cannot see: the canary would let them sense it.'
        : n >= 13 && !u.lantern
          ? 'The dwarves get lost in the dark: the lantern would lengthen their senses.'
          : n >= 7 && !u.waterSmell
            ? 'The clan flounders in the river: the water sense would help it find the fords.'
            : !u.memory
              ? 'The dwarves hesitate and retrace their steps: memory would help them.'
              : !u.echo
                ? 'The dwarves cannot see past the next cell: echo would tell them where there is free space.'
                : u.neurons < 5
                  ? 'The level is hard for such a small brain: +4 neurons.'
                  : 'The clan is stuck: more dwarves or more training maps give evolution more material.';
    this.event('info', `Level ${n}, ${this.generation - this.levelSince} generations without passing. ${suggestion}`);
  }

  /** Remembers today's champion as the "before" of the current level. */
  private markLevelStart(): void {
    const champion = this.members[0]!;
    this.levelStart = { level: this.frontier, generation: this.generation, name: memberName(champion), genome: Array.from(champion.genome), hidden: hiddenOf(this.shape) };
  }

  /**
   * Learned milestones (DESIGN.md §11.9): compares how the training games on
   * the frontier ended in the first OUTCOME_WINDOW generations on this level
   * with the last OUTCOME_WINDOW. A big drop of a cause of death, or a big
   * rise of the arrivals, is told once per level.
   */
  private learnedEvents(): void {
    const points = this.history.filter((p) => p.level === this.frontier && p.outcomes);
    if (points.length < 2 * OUTCOME_WINDOW) return;
    const then = averageOutcomes(points.slice(0, OUTCOME_WINDOW))!;
    const now = averageOutcomes(points.slice(-OUTCOME_WINDOW))!;
    const n = this.frontier;
    const pctOf = (v: number): string => `${Math.round(v * 100)}%`;
    const tell = (what: string, text: string): void => {
      const key = `${n}:${what}`;
      if (this.learned.has(key)) return;
      this.learned.add(key);
      this.event('learned', text);
    };
    const learned = learnedSignals(then, now);
    if (learned.arrived) {
      tell('ladder', `The clan has learned to reach the ladder of level ${n}: arrivals ${pctOf(then.arrived)} → ${pctOf(now.arrived)}.`);
    }
    if (learned.drowned) {
      tell('drowned', `The clan has learned to cross the water at the fords: drowned ${pctOf(then.drowned)} → ${pctOf(now.drowned)}.`);
    }
    if (learned.collapse) {
      tell('collapse', `The clan has learned to keep away from collapses: buried ${pctOf(then.collapse)} → ${pctOf(now.collapse)}.`);
    }
    if (learned.energy) {
      const how = n >= MECHANIC_FROM.gas ? 'to spare its energy and avoid the gas' : 'to spare its energy';
      tell('energy', `The clan has learned ${how}: exhausted ${pctOf(then.energy)} → ${pctOf(now.energy)}.`);
    }
  }

  /** How many lineages are still alive, and the largest ones. */
  lineages(): Array<{ lineage: string; count: number }> {
    const counts = new Map<string, number>();
    for (const m of this.members) counts.set(m.lineage, (counts.get(m.lineage) ?? 0) + 1);
    return [...counts.entries()].map(([lineage, count]) => ({ lineage, count })).sort((a, b) => b.count - a.count);
  }

  event(kind: EventKind, text: string): void {
    const e: ChronicleEvent = { g: this.generation, level: this.frontier, kind, text };
    this.chronicle.push(e);
    if (this.chronicle.length > CLAN_RULES.CHRONICLE_MAX) this.chronicle.shift();
    this.pending.push(e);
  }

  /** The events not yet delivered (those outside `step`, like purchases and descents). */
  takeEvents(): ChronicleEvent[] {
    const out = this.pending;
    this.pending = [];
    return out;
  }
}

function pct(v: number): string {
  return `${Math.round(v * 100)}%`;
}

function newMechanicText(level: number): string {
  switch (level) {
    case MECHANIC_FROM.hunger:
      return ' Here the dwarves set out hungrier, and the ladder can be farther than their energy: the mushrooms on the way are the way down.';
    case 7:
      return ' Here there is water: whoever stays in it too long drowns.';
    case 10:
      return ' Here unstable rock collapses three ticks after digging.';
    case 13:
      return ' Here it is dark: the senses reach less far.';
    case 16:
      return ' Here there is gas, invisible: it drains energy from whoever passes through.';
    default:
      return '';
  }
}
