/**
 * The infinite mine in the terminal (DESIGN.md §11.9): the main mode of
 * `npm start`.
 *
 *   - on the left the frontier level, with the clan's champion attempting it
 *     live on an exam variant (then the next one, with the updated champion);
 *   - on the right the requirement to descend, the progress and the clan's
 *     chronicle;
 *   - the clan evolves in a worker_thread (`delveWorker.ts`), at a fixed pace.
 *
 * The clan descends by itself as soon as it is ready (a: auto descent on/off,
 * d: descend by hand). Keys: b shop · l hall of fame (race against an
 * ancestor) · g lesson · c brain/chronicle · space pause · t turbo · +/- speed
 * · ? help · q quit.
 */

import { emitKeypressEvents } from 'node:readline';
import { Worker } from 'node:worker_threads';
import { ACTIONS, type Action } from '../config.ts';
import { explain } from '../agent/explain.ts';
import { Clan, CLAN_RULES, EXAM_ATTEMPTS, examNeeded, learnedSignals, type ChronicleEvent, type Demo, type EventKind } from '../delve/clan.ts';
import { delveShape } from '../delve/grow.ts';
import { clanView, PACE, type ClanView, type HostRequest, type HostResponse } from '../delve/host.ts';
import { generateLevel, MECHANIC_FROM, MIN_MAP, type Level, type MapSize } from '../delve/levels.ts';
import { delveBrain, DelveRun } from '../delve/run.ts';
import { ladderSensed, readDelveSensors, senseRadius } from '../delve/senses.ts';
import { SHOP, sensesOf, worldWith, type ItemId } from '../delve/shop.ts';
import { CONTEXT_TEXT, signed } from '../delve/council.ts';
import { createWorld, isOver, stepWorld, type DeathCause, type Dwarf, type World } from '../world/world.ts';
import { bar, signedBar } from './app.ts';
import { WORLD } from '../config.ts';
import { DWARF_COLORS, drawMine, type MineDwarf } from './mine.ts';
import { Screen, signedRgb, type ColorMode, type Rgb } from './screen.ts';

const C = {
  frame: [104, 98, 92] as Rgb,
  title: [96, 220, 235] as Rgb,
  text: [222, 214, 200] as Rgb,
  muted: [140, 130, 118] as Rgb,
  gold: [244, 196, 48] as Rgb,
  warn: [250, 210, 90] as Rgb,
  bad: [240, 106, 90] as Rgb,
  good: [140, 220, 120] as Rgb,
  accent: [96, 210, 255] as Rgb,
};

const EVENT_COLORS: Record<EventKind, Rgb> = {
  ladder: [120, 255, 170],
  exam: [96, 210, 255],
  level: [255, 214, 90],
  shop: [230, 160, 255],
  lineage: [200, 180, 150],
  lesson: [255, 160, 110],
  learned: [200, 250, 110],
  info: [150, 140, 128],
};

/**
 * A rival racing today's champion on stage: an ancestor from the hall of
 * fame, or the champion the clan had when it arrived at this level (the
 * automatic "before and after").
 */
interface Rival {
  readonly name: string;
  readonly genome: number[];
  readonly hidden: number[];
  /** Shown after the name, e.g. "champion of level 3". */
  readonly caption: string;
  readonly beforeAfter: boolean;
}

/** One stage game in BEFORE_AFTER_EVERY is the automatic before/after race. */
const BEFORE_AFTER_EVERY = 3;
/** ...once the clan has trained at least this many generations on the level. */
const BEFORE_AFTER_AFTER = 10;

/** Speed of the scene, in ticks per second: slow by default, to follow the dwarf. */
const SPEEDS = [2, 4, 6, 10, 20, 50];
const DEFAULT_SPEED = 2;
const EXAM_VARIANTS_SHOWN = 8;
/** Pause between one run on stage and the next, to read how it ended. */
const RESULT_PAUSE_MS = 2500;

const DEATH_TEXT: Record<DeathCause, string> = { energy: 'exhausted', drowned: 'drowned', collapse: 'buried by a collapse' };
const OUTCOME_TEXT: Record<string, string> = {
  move: 'moves',
  eat: 'eats a mushroom',
  swim: 'swims',
  gas: 'is in gas!',
  exit: 'takes the ladder!',
  dig: 'digs',
  'dig-gold': 'digs gold!',
  'dig-unstable': 'digs unstable rock!',
  bump: 'bumps into bedrock',
  idle: 'stays still',
  dead: 'dead',
};

type Overlay = 'none' | 'shop' | 'hall' | 'help';

interface Showcase {
  readonly run: DelveRun;
  readonly names: readonly string[];
  readonly race: boolean;
  /** The ancestor racing the champion (to rebuild the race at another size). */
  readonly raceWith?: Rival;
  readonly variant: number;
  /** The replay of the arrival that took the clan down a level. */
  readonly descent?: { readonly from: number; readonly to: number };
  finishedAt: number | null;
  /** The ladder has been found (a dwarf sensed it): from here on it is visible. */
  found: boolean;
}

interface Lesson {
  readonly level: Level;
  readonly world: World;
  readonly radius: number;
  readonly demos: Demo[];
  attempts: number;
  found: boolean;
}

/** The largest stage map (beyond this the map stops growing and the panel gets wider). */
const MAX_STAGE: MapSize = { width: 120, height: 70 };

export interface StageLayout {
  readonly cellWidth: 1 | 2;
  readonly framed: boolean;
  readonly panelW: number;
  /** The stage map fills what the panel leaves free. */
  readonly map: MapSize;
}

/**
 * How the screen is split (DESIGN.md §11.9): the panel takes about 30% of the
 * width (36–46 columns), the stage map everything else, so there is no black
 * space left. Training and exams still use the standard 40×30 maps: the stage
 * is the same level with more (or less) room around it. Returns null if the
 * window is too small even for the smallest map.
 */
export function stageLayout(width: number, height: number): StageLayout | null {
  for (const framed of [true, false]) {
    if (framed && (width < 120 || height < 34)) continue;
    const areaW = width - (framed ? 8 : 0);
    const areaH = height - (framed ? 4 : 0);
    const basePanel = Math.max(36, Math.min(46, Math.floor(areaW * 0.3)));
    const mapH = Math.min(MAX_STAGE.height, areaH - 2); // two lines of keys below the map
    for (const cellWidth of [2, 1] as const) {
      const mapW = Math.min(MAX_STAGE.width, Math.floor((areaW - basePanel - 2) / cellWidth));
      if (mapW >= MIN_MAP.width && mapH >= MIN_MAP.height) {
        return { cellWidth, framed, panelW: areaW - mapW * cellWidth - 2, map: { width: mapW, height: mapH } };
      }
    }
  }
  return null;
}

export interface DelveOptions {
  readonly savePath: string;
  readonly seed: number;
  readonly fresh: boolean;
  /** Also set the council's experience aside (`--forget`). */
  readonly forget?: boolean;
  /** Worker threads for the clan's games (0 = all in the clan's thread). */
  readonly workers?: number;
  readonly colorMode: ColorMode;
}

export class DelveApp {
  private readonly options: DelveOptions;
  private view: ClanView | null = null;
  private paused = false;
  private turbo = false;
  private gensPerSecond = 0;
  private worker: Worker | null = null;
  private showcase: Showcase | null = null;
  private variant = 0;
  private speedIndex = DEFAULT_SPEED;
  private accumulator = 0;
  private lastFrame = performance.now();
  private overlay: Overlay = 'none';
  private panel: 'chronicle' | 'brain' = 'chronicle';
  private hallIndex = 0;
  private lesson: Lesson | null = null;
  private message = '';
  private messageBad = false;
  private timer: NodeJS.Timeout | null = null;
  private lastScreen: Screen | null = null;
  private framesSinceRepaint = 0;
  /** Size of the stage map, from the window (training always uses 40×30). */
  /** Why the clan could not be loaded or created (shown instead of the map). */
  private startError: string | null = null;
  private stageSize: MapSize = { width: WORLD.WIDTH, height: WORLD.HEIGHT };
  private quitting = false;

  constructor(options: DelveOptions) {
    this.options = options;
  }

  // -------------------------------------------------------------------------
  // Startup and exit
  // -------------------------------------------------------------------------

  start(): void {
    const stdin = process.stdin;
    emitKeypressEvents(stdin);
    stdin.setRawMode(true);
    stdin.resume();
    stdin.on('keypress', (str: string | undefined, key: { name?: string; ctrl?: boolean; shift?: boolean }) => this.onKey(str ?? '', key ?? {}));
    process.stdout.write('\x1b[?1049h\x1b[?25l\x1b[2J');
    process.stdout.on('resize', () => {
      this.lastScreen = null;
    });
    process.on('exit', () => this.restoreTerminal());
    this.worker = new Worker(new URL('./delveWorker.ts', import.meta.url));
    this.worker.on('message', (message: HostResponse) => this.onHost(message));
    this.worker.on('error', (error: Error) => this.say(`Worker error: ${error.message}`, true));
    this.send({ type: 'start', savePath: this.options.savePath, seed: this.options.seed, fresh: this.options.fresh, forget: this.options.forget ?? false, workers: this.options.workers ?? 0 });
    this.timer = setInterval(() => this.frame(), 50);
  }

  private send(message: HostRequest): void {
    this.worker?.postMessage(message);
  }

  private restoreTerminal(): void {
    process.stdout.write('\x1b[0m\x1b[?25h\x1b[?1049l');
    if (process.stdin.isTTY) process.stdin.setRawMode(false);
  }

  /** Before quitting, the worker saves the clan. */
  private quit(): void {
    if (this.quitting) return;
    this.quitting = true;
    if (!this.view) {
      this.exitNow(); // no clan was loaded: nothing to save
      return;
    }
    this.say('saving the clan…');
    this.send({ type: 'save' });
    setTimeout(() => this.exitNow(), 3000); // in case the worker doesn't answer
  }

  private exitNow(): void {
    if (this.timer) clearInterval(this.timer);
    void this.worker?.terminate();
    this.restoreTerminal();
    if (this.view) {
      console.log(`Clan saved to ${this.options.savePath}: generation ${this.view.generation}, level ${this.view.frontier}. See you soon!`);
    }
    process.exit(0);
  }

  private onHost(message: HostResponse): void {
    switch (message.type) {
      case 'view': {
        const previous = this.view?.frontier ?? message.view.frontier;
        const frontierChanged = this.view !== null && this.view.frontier !== message.view.frontier;
        this.view = message.view;
        this.paused = message.paused;
        this.turbo = message.turbo;
        this.gensPerSecond = message.gensPerSecond;
        if (frontierChanged) {
          this.variant = 0;
          // the level changed: first the dwarf that took the clan down, then the new level
          this.showcase = this.lesson ? null : this.descentShowcase(previous);
        }
        break;
      }
      case 'message':
        this.say(message.text, message.bad);
        break;
      case 'saved':
        if (this.quitting) this.exitNow();
        else this.say(`saved clan to ${message.path}`);
        break;
      case 'error':
        this.say(message.message, true);
        // before the first view an error means the clan could not start: show it instead of "Loading…"
        if (!this.view) this.startError = message.message;
        break;
    }
  }

  private say(text: string, bad = false): void {
    this.message = text;
    this.messageBad = bad;
  }

  // -------------------------------------------------------------------------
  // The scene: the champion (or a race against an ancestor) on the frontier level
  // -------------------------------------------------------------------------

  /**
   * The descent moment: the exam champion that took the clan down plays the
   * level it has just passed, on a stage-size variant where it does reach the
   * ladder (tried on the exam variants, a few milliseconds each). If it
   * reaches it on none of them, the scene goes straight to the new level.
   */
  private descentShowcase(from: number): Showcase | null {
    const view = this.view!;
    const hero = view.hall.at(-1);
    if (!hero || hero.level !== from) return null;
    const senses = sensesOf(view.upgrades);
    for (let v = 0; v < EXAM_VARIANTS_SHOWN; v += 1) {
      const level = generateLevel(view.seed, from, 'exam', v, this.stageSize);
      const world = worldWith(level.params.world, view.upgrades);
      const trial = new DelveRun(level, [delveBrain(hero.genome, delveShape(hero.hidden))], senses, world);
      trial.run();
      if (!trial.result(0).arrived) continue;
      const run = new DelveRun(level, [delveBrain(hero.genome, delveShape(hero.hidden))], senses, world);
      return { run, names: [`${hero.name} · takes the clan down`], race: false, variant: v, descent: { from, to: view.frontier }, finishedAt: null, found: false };
    }
    return null;
  }

  /** The before/after rival, when it's its turn (every BEFORE_AFTER_EVERY games, after some training). */
  private beforeAfterRival(): Rival | undefined {
    const view = this.view;
    const start = view?.levelStart;
    if (!view || !start || start.level !== view.frontier) return undefined;
    if (view.generation - start.generation < BEFORE_AFTER_AFTER || this.variant % BEFORE_AFTER_EVERY !== BEFORE_AFTER_EVERY - 1) return undefined;
    return { name: start.name, genome: start.genome, hidden: start.hidden, caption: `generation ${start.generation}, on arrival`, beforeAfter: true };
  }

  /**
   * Who goes on stage: the dwarf that reached the ladder most often at the
   * last exam of this level (the one that makes the clan descend), or the best
   * in training if there is no exam yet.
   */
  private stageChampion(): { name: string; genome: number[]; hidden: number[]; caption: string } {
    const view = this.view!;
    const exam = view.exam && view.exam.level === view.frontier ? view.exam : null;
    if (exam) {
      return { ...exam.champion, caption: `exam ${exam.champion.arrivals}/${CLAN_RULES.EXAM_VARIANTS}` };
    }
    return { ...view.champion, caption: 'training best' };
  }

  private newShowcase(race?: Rival): Showcase | null {
    const view = this.view;
    if (!view) return null;
    const level = generateLevel(view.seed, view.frontier, 'exam', this.variant % EXAM_VARIANTS_SHOWN, this.stageSize);
    const star = this.stageChampion();
    const champion = delveBrain(star.genome, delveShape(star.hidden));
    const brains = race ? [delveBrain(race.genome, delveShape(race.hidden)), champion] : [champion];
    const names = race ? [`${race.name} (${race.caption})`, `${star.name} (today, generation ${view.generation})`] : [`${star.name} · ${star.caption}`];
    const run = new DelveRun(level, brains, sensesOf(view.upgrades), worldWith(level.params.world, view.upgrades));
    return { run, names, race: Boolean(race), ...(race ? { raceWith: race } : {}), variant: this.variant % EXAM_VARIANTS_SHOWN, finishedAt: null, found: false };
  }

  /** One tick on stage; the ladder becomes visible once a dwarf senses it (or takes it). */
  private stepShow(show: Showcase): void {
    show.run.step();
    if (!show.found && show.run.world.dwarves.some((d) => d.escaped || ladderSensed(d, show.run.level.ladder, show.run.radius))) {
      show.found = true;
    }
  }

  /**
   * The stage follows the window: when the free space changes, the game on
   * stage restarts at the new size (a lesson keeps its recorded moves).
   */
  private fitStage(width: number, height: number): void {
    const layout = stageLayout(width, height);
    if (!layout) return;
    const size = layout.map;
    if (size.width === this.stageSize.width && size.height === this.stageSize.height) return;
    this.stageSize = size;
    if (this.showcase) this.showcase = this.newShowcase(this.showcase.raceWith);
    if (this.lesson) this.lesson = this.lessonMap(this.lesson);
  }

  private frame(): void {
    const now = performance.now();
    const dt = Math.min(0.25, (now - this.lastFrame) / 1000);
    this.lastFrame = now;
    const width = Math.max(1, (process.stdout.columns ?? 120) - 1);
    const height = process.stdout.rows ?? 40;
    this.fitStage(width, height);
    if (!this.lesson && this.view) {
      if (!this.showcase) this.showcase = this.newShowcase(this.beforeAfterRival());
      const show = this.showcase;
      if (show && !this.paused) {
        if (!show.run.done) {
          this.accumulator += dt * (SPEEDS[this.speedIndex] ?? 6);
          const ticks = Math.min(200, Math.floor(this.accumulator));
          this.accumulator -= ticks;
          for (let i = 0; i < ticks && !show.run.done; i += 1) this.stepShow(show);
        } else if (show.finishedAt === null) {
          show.finishedAt = Date.now();
          this.accumulator = 0;
        } else if (Date.now() - show.finishedAt > RESULT_PAUSE_MS) {
          this.variant += 1;
          this.showcase = this.newShowcase(this.beforeAfterRival());
        }
      }
    }
    const screen = this.draw(width, height);
    this.framesSinceRepaint += 1;
    const repaint = this.framesSinceRepaint >= 60;
    if (repaint) this.framesSinceRepaint = 0;
    const out = screen.renderDiff(this.lastScreen, repaint);
    if (out) process.stdout.write(out);
    this.lastScreen = screen;
  }

  // -------------------------------------------------------------------------
  // Keyboard
  // -------------------------------------------------------------------------

  private onKey(str: string, key: { name?: string; ctrl?: boolean; shift?: boolean }): void {
    if ((key.ctrl && key.name === 'c') || (str === 'q' && !this.lesson)) {
      this.quit();
      return;
    }
    if (key.ctrl && key.name === 'l') {
      this.lastScreen = null;
      return;
    }
    if (this.lesson) {
      this.onLessonKey(str, key);
      return;
    }
    if (this.overlay === 'shop') {
      // careful: ''.indexOf('') is 0, and special keys (esc, arrows) have an empty str
      const index = str.length === 1 ? 'abcdefghijkl'.indexOf(str) : -1;
      if (index >= 0 && SHOP[index]) {
        this.send({ type: 'buy', id: SHOP[index].id as ItemId });
        return;
      }
      if (str === 'b' || key.name === 'escape') this.overlay = 'none';
      return;
    }
    if (this.overlay === 'hall') {
      const hall = this.view?.hall ?? [];
      if (key.name === 'up') this.hallIndex = Math.max(0, this.hallIndex - 1);
      else if (key.name === 'down') this.hallIndex = Math.min(hall.length - 1, this.hallIndex + 1);
      else if (key.name === 'return' && hall[this.hallIndex]) {
        const e = hall[this.hallIndex]!;
        this.showcase = this.newShowcase({ name: e.name, genome: e.genome, hidden: e.hidden, caption: `champion of level ${e.level}`, beforeAfter: false });
        this.overlay = 'none';
        this.say('race: the champion of back then against today\'s, on the same level');
      } else if (str === 'l' || key.name === 'escape') this.overlay = 'none';
      return;
    }
    if (this.overlay === 'help') {
      this.overlay = 'none';
      return;
    }
    switch (str) {
      case '?':
      case 'h':
        this.overlay = 'help';
        return;
      case 'b':
        this.overlay = 'shop';
        return;
      case 'l':
        if ((this.view?.hall.length ?? 0) === 0) this.say('the hall of fame is empty: the first champion enters when the clan descends', true);
        else {
          this.overlay = 'hall';
          this.hallIndex = (this.view?.hall.length ?? 1) - 1;
        }
        return;
      case 'd':
        this.send({ type: 'descend' });
        return;
      case 'a':
        this.send({ type: 'auto', on: !(this.view?.autoDescend ?? true) });
        return;
      case 's':
        this.send({ type: 'autoShop', on: !(this.view?.council.on ?? true) });
        return;
      case 'g':
        this.startLesson();
        return;
      case 'c':
        this.panel = this.panel === 'chronicle' ? 'brain' : 'chronicle';
        return;
      case ' ':
        this.send({ type: 'pause', paused: !this.paused });
        return;
      case 't':
        this.send({ type: 'turbo', on: !this.turbo });
        return;
      case '+':
      case '=':
        this.speedIndex = Math.min(SPEEDS.length - 1, this.speedIndex + 1);
        return;
      case '-':
        this.speedIndex = Math.max(0, this.speedIndex - 1);
        return;
      case 'n':
        // the next run on stage, right away
        this.variant += 1;
        this.showcase = this.newShowcase();
        return;
    }
  }

  // -------------------------------------------------------------------------
  // Lesson: the player guides a dwarf, the clan learns from their moves
  // -------------------------------------------------------------------------

  private startLesson(): void {
    const view = this.view;
    if (!view) return;
    this.lesson = this.lessonMap({ demos: [], attempts: 0 });
    this.say('lesson: guide the dwarf to the ladder ▼ yourself');
  }

  /** A lesson map at the stage size (training variants far from those the clan used early on). */
  private lessonMap(from: Pick<Lesson, 'demos' | 'attempts'>): Lesson {
    const view = this.view!;
    const level = generateLevel(view.seed, view.frontier, 'train', 1000 + from.attempts, this.stageSize);
    const world = createWorld(level.map, 1, worldWith(level.params.world, view.upgrades));
    const radius = senseRadius(level.params, sensesOf(view.upgrades));
    return { level, world, radius, demos: from.demos, attempts: from.attempts, found: ladderSensed(world.dwarves[0]!, level.ladder, radius) };
  }

  private onLessonKey(str: string, key: { name?: string }): void {
    const lesson = this.lesson!;
    const keys: Record<string, Action> = { up: 'UP', down: 'DOWN', left: 'LEFT', right: 'RIGHT', w: 'UP', s: 'DOWN', a: 'LEFT', d: 'RIGHT' };
    const action = keys[key.name ?? ''] ?? (str === '.' ? 'IDLE' : undefined);
    if (key.name === 'escape') {
      this.lesson = null;
      this.say('lesson cancelled');
      return;
    }
    if (key.name === 'return') {
      if (lesson.demos.length < 10) {
        this.say('a lesson needs at least 10 moves', true);
        return;
      }
      this.send({ type: 'lesson', demos: lesson.demos.map((d) => ({ input: Array.from(d.input), action: d.action })) });
      this.lesson = null;
      this.say('lesson sent: the clan is learning…');
      return;
    }
    if (str === 'r' || (isOver(lesson.world) && action)) {
      // another variant, keeping the moves already recorded
      this.lesson = this.lessonMap({ demos: lesson.demos, attempts: lesson.attempts + 1 });
      return;
    }
    if (!action || isOver(lesson.world)) return;
    const dwarf = lesson.world.dwarves[0]!;
    const input = readDelveSensors(lesson.world, dwarf, lesson.level.ladder, lesson.radius, sensesOf(this.view!.upgrades));
    lesson.demos.push({ input, action: ACTIONS.indexOf(action) });
    stepWorld(lesson.world, [action]);
    if (!lesson.found && ladderSensed(dwarf, lesson.level.ladder, lesson.radius)) {
      lesson.found = true;
      this.say('you found the ladder ▼!');
    }
    if (dwarf.escaped) this.say(`arrived! ${lesson.demos.length} moves recorded: enter to teach them to the clan, r for another map`);
    else if (!dwarf.alive) this.say(`dead (${DEATH_TEXT[dwarf.deathCause ?? 'energy']}): r to retry, enter to teach what you did`, true);
  }

  // -------------------------------------------------------------------------
  // Drawing
  // -------------------------------------------------------------------------

  private draw(width: number, height: number): Screen {
    const screen = new Screen(width, height, this.options.colorMode);
    const layout = stageLayout(width, height);
    if (!layout) {
      screen.text(1, 1, 'Deep Delve · infinite mine', { fg: C.title, bold: true });
      screen.text(1, 3, `The terminal is ${width + 1}×${height}: at least ${MIN_MAP.width + 39}×${MIN_MAP.height + 2} characters are needed.`, { fg: C.warn });
      screen.text(1, 4, 'Widen the window or shrink the font (q to quit).', { fg: C.muted });
      return screen;
    }
    const { cellWidth, framed, panelW } = layout;
    const mapW = layout.map.width;
    const mapH = layout.map.height;
    const view = this.view;
    let area = { x: 0, y: 0, w: width, h: height };
    if (framed) {
      const title = `Deep Delve · Infinite mine${view ? ` · level ${view.frontier}` : ''}`;
      area = screen.frame(0, 0, mapW * cellWidth + 2 + panelW + 8, mapH + 4, title, C.frame, C.title);
    }
    const mapLeft = area.x;
    const panelX = mapLeft + mapW * cellWidth + 2;
    for (let y = area.y; y < area.y + area.h; y += 1) screen.text(panelX - 2, y, '│', { fg: C.frame });

    if (!view) {
      // until the background worker sends the first view of the clan
      if (this.startError) {
        const lines = [
          'The clan could not be started:',
          ...wrap(this.startError, mapW * cellWidth - 4),
          '',
          `The save is still in ${this.options.savePath}. To start a new clan:`,
          '  npm start -- --new',
          'or keep the old one and play another file:',
          '  npm start -- --save saves/other.json',
          '',
          'q to quit',
        ];
        lines.forEach((l, i) => screen.text(mapLeft + 2, area.y + 2 + i, l, { fg: i === 0 ? C.bad : C.text }));
        return screen;
      }
      const loading = this.options.fresh ? 'Creating a new clan…' : `Loading the clan from ${this.options.savePath}…`;
      screen.text(mapLeft + 2, area.y + 2, loading, { fg: C.muted });
      return screen;
    }
    this.drawMap(screen, mapLeft, area.y, cellWidth);
    const keys = this.lesson
      ? ['arrows/WASD move · . stay · r other map · enter teach · esc cancel']
      : ['b shop · s council · l hall · g lesson · c brain · a auto descent', 'space pause · t turbo · +/- speed · n next · ? help · q quit'];
    keys.forEach((k, i) => {
      if (mapH + i < area.h) screen.text(mapLeft, area.y + mapH + i, k.slice(0, mapW * cellWidth), { fg: C.muted });
    });
    this.drawPanel(screen, panelX, area.y, panelW, area.h, !framed);

    if (this.overlay === 'shop') this.drawShop(screen, mapLeft + 2, area.y + 1);
    else if (this.overlay === 'hall') this.drawHall(screen, mapLeft + 2, area.y + 2);
    else if (this.overlay === 'help') this.drawHelp(screen, mapLeft + 2, area.y + 1);
    return screen;
  }

  private drawMap(screen: Screen, left: number, top: number, cellWidth: 1 | 2): void {
    if (this.lesson) {
      const { world, level, radius } = this.lesson;
      const d = world.dwarves[0]!;
      drawMine(screen, left, top, world.grid, [{ x: d.x, y: d.y, alive: d.alive, selected: true, ghost: false, color: DWARF_COLORS[3]! }], this.overlay_(world, d, level, radius, this.lesson.found), cellWidth);
      return;
    }
    const show = this.showcase;
    if (!show) return;
    const world = show.run.world;
    const dwarves: MineDwarf[] = world.dwarves.map((d, i) => ({
      x: d.x,
      y: d.y,
      alive: d.alive,
      selected: i === world.dwarves.length - 1,
      ghost: false,
      color: show.race ? DWARF_COLORS[i === 0 ? 2 : 0]! : DWARF_COLORS[0]!,
    }));
    const main = world.dwarves.at(-1)!;
    drawMine(screen, left, top, world.grid, dwarves, this.overlay_(world, main, show.run.level, show.run.radius, show.found), cellWidth);
  }

  private overlay_(world: World, dwarf: Dwarf, level: Level, radius: number, found: boolean): Parameters<typeof drawMine>[5] {
    const dark = level.params.level >= MECHANIC_FROM.dark;
    return {
      // until someone finds it, the ladder looks like the ground that was there before
      ...(found ? {} : { disguise: { x: level.ladder.x, y: level.ladder.y, as: level.under } }),
      visited: dwarf.visited,
      collapses: world.pendingCollapses.map((c) => ({ x: c.x, y: c.y, ticksLeft: c.at - world.tick + 1 })),
      collapseRadius: world.config.COLLAPSE_RADIUS,
      ...(dark && !dwarf.escaped ? { fog: { center: dwarf, radius } } : {}),
    };
  }

  private drawPanel(screen: Screen, x: number, y: number, w: number, h: number, compact: boolean): void {
    const view = this.view!;
    let row = y;
    const bottom = y + h;
    const line = (text: string, fg: Rgb = C.text, bold = false): void => {
      if (row < bottom) screen.text(x, row, text.slice(0, w), { fg, bold });
      row += 1;
    };
    const rule = (label: string): void => {
      if (row < bottom) screen.text(x, row, `── ${label} ${'─'.repeat(Math.max(0, w - label.length - 4))}`.slice(0, w), { fg: C.frame });
      row += 1;
    };

    if (compact) line(`Infinite mine · level ${view.frontier} · ? help`, C.title, true);
    const pace = this.paused ? 'paused' : this.turbo ? `turbo ${this.gensPerSecond.toFixed(1)} gen/s` : `${this.gensPerSecond > 0 ? this.gensPerSecond.toFixed(1) : PACE} gen/s`;
    line(`Level ${view.frontier} · generation ${view.generation} · ${pace}`, C.title, true);
    const mechanics = (Object.entries(MECHANIC_FROM) as Array<[string, number]>).filter(([, from]) => view.frontier >= from).map(([m]) => m);
    line(mechanics.length > 0 ? `hazards: ${mechanics.join(', ')}` : 'hazards: none, just rock', C.muted);

    // to descend
    const gate = view.gate;
    rule(`to descend to level ${view.frontier + 1} · ${view.autoDescend ? 'auto' : 'manual'}`);
    const reached = Math.round((gate.rate ?? 0) * EXAM_ATTEMPTS);
    const needed = examNeeded(view.frontier);
    const barW = Math.max(8, w - 22);
    // the exam as a count: not every dwarf has to make it, only `needed` attempts out of EXAM_ATTEMPTS
    // (the mean of the last EXAM_WINDOW exams)
    line(`exam ${bar(reached / needed, barW)} ${String(reached).padStart(2)}/${EXAM_ATTEMPTS} ≥${needed}`, gate.skillOk ? C.good : C.text);
    line(`gold ${bar(gate.gold / gate.cost, barW)} ${String(Math.floor(gate.gold)).padStart(4)}/${gate.cost}♦`, gate.goldOk ? C.good : C.gold);
    if (gate.ready) line(view.autoDescend ? `▶ descending to level ${view.frontier + 1}…` : `▶ press d to descend to level ${view.frontier + 1}`, C.accent, true);
    else if (gate.rate === null) line(`exam ${gate.exams} of ${CLAN_RULES.EXAM_WINDOW}: the mean of ${CLAN_RULES.EXAM_WINDOW} decides`, C.muted);
    else if (!gate.skillOk) line(`last ${CLAN_RULES.EXAM_WINDOW} exams: ${reached} of ${EXAM_ATTEMPTS} on average, ${needed} needed`, C.muted);
    else line('skilled enough: gold is missing', C.muted);
    const council = view.council;
    if (council.on && council.trial) line(`council: judging ${council.trial.item} ${council.trial.done}/${council.trial.window}`, C.accent);

    // on stage
    rule(this.lesson ? 'lesson' : 'on stage');
    if (this.lesson) {
      const d = this.lesson.world.dwarves[0]!;
      line(`you lead · ${this.lesson.demos.length} moves · ${this.lesson.found ? 'ladder found ▼' : 'search for the ladder'}`, C.accent);
      this.dwarfLines(d, this.lesson.world, line);
    } else if (this.showcase) {
      const show = this.showcase;
      show.run.world.dwarves.forEach((d, i) => {
        const color = show.race ? DWARF_COLORS[i === 0 ? 2 : 0]! : DWARF_COLORS[0]!;
        line(`☻ ${show.names[i] ?? ''}`, color, true);
        this.dwarfLines(d, show.run.world, line, show.race);
      });
      line(show.found ? 'ladder found ▼' : 'searching for the ladder…', show.found ? C.good : C.warn);
      if (show.descent) line(`▼ the clan goes down to level ${show.descent.to}`, C.accent, true);
      else if (show.raceWith?.beforeAfter) line('before and after: the same level, then and now', C.accent);
      else if (!show.race) line(`exam variant ${show.variant + 1} of ${EXAM_VARIANTS_SHOWN} · ${SPEEDS[this.speedIndex]} ticks/s`, C.muted);
    }

    // brain or chronicle
    if (this.panel === 'brain' && !this.lesson && this.showcase) {
      this.drawBrain(screen, x, row, w, bottom - row - 2);
      row = bottom - 2;
    } else {
      // progress
      rule('progress');
      const points = view.history.filter((p) => p.level === view.frontier);
      const arrive = points.map((p) => p.arrive);
      const exams = points.filter((p) => p.exam !== undefined).map((p) => p.exam!);
      const sparkW = Math.max(8, w - 18);
      line(`training ${sparkline(arrive, sparkW)} ${pct(arrive.at(-1) ?? 0).padStart(4)}`, C.good);
      line(`exam     ${sparkline(exams, sparkW)} ${pct(exams.at(-1) ?? 0).padStart(4)}`, C.accent);
      line(`${view.population} dwarves · ${view.trainMaps} maps · neurons ${view.hidden.join('+')}`, C.muted);
      this.outcomeLines(view, w, rule, line);
      rule('chronicle');
      const lines = chronicleLines(view.chronicle, w);
      const room = Math.max(0, bottom - row - 2);
      for (const l of lines.slice(0, room)) line(l.text, l.color);
      row = Math.max(row, bottom - 2);
    }

    // message at the bottom
    row = bottom - 2;
    if (this.message) {
      for (const l of wrap(this.message, w).slice(0, 2)) line(l, this.messageBad ? C.bad : C.warn);
    }
  }

  /**
   * How the clan's training games end on this level, in the first generations
   * on it ("then") and in the last ones ("now"): it says *what* the clan has
   * learned (DESIGN.md §11.9). A cause that has dropped a lot gets "learned".
   */
  private outcomeLines(view: ClanView, w: number, rule: (label: string) => void, line: (text: string, fg?: Rgb, bold?: boolean) => void): void {
    const then = view.outcomesThen;
    const now = view.outcomesNow;
    rule(now ? 'how games end · then → now' : 'how games end');
    if (!then) {
      line('measuring the first generations…', C.muted);
      return;
    }
    const current = now ?? then;
    const signals = now ? learnedSignals(then, now) : null;
    const rows: Array<{ label: string; key: keyof typeof current; color: Rgb; good: boolean }> = [
      { label: 'arrived', key: 'arrived', color: C.good, good: true },
      { label: 'exhausted', key: 'energy', color: [230, 180, 90], good: false },
      { label: 'drowned', key: 'drowned', color: [90, 160, 255], good: false },
      { label: 'buried', key: 'collapse', color: [236, 120, 56], good: false },
      { label: 'wandering', key: 'timeout', color: C.muted, good: false },
    ];
    const barW = Math.max(6, w - 30);
    for (const r of rows) {
      const a = then[r.key];
      const b = current[r.key];
      if (Math.max(a, b) < 0.02 && r.key !== 'arrived') continue; // a cause that never happens here
      const learned = signals !== null && r.key !== 'timeout' && signals[r.key];
      const trend = now ? `${pct(a).padStart(4)} → ${pct(b).padStart(4)}` : pct(a).padStart(4);
      line(`${r.label.padEnd(10)}${bar(b, barW)} ${trend}${learned ? ' ✓' : ''}`, learned ? C.accent : r.color, learned);
    }
  }

  private dwarfLines(d: Dwarf, world: World, line: (text: string, fg?: Rgb, bold?: boolean) => void, short = false): void {
    const energyMax = world.config.START_ENERGY;
    let status: string;
    let color = C.text;
    if (d.escaped) {
      status = `reached the ladder! tick ${d.escapeTick + 1}, energy ${d.energy.toFixed(0)}`;
      color = C.good;
    } else if (!d.alive) {
      status = `dead: ${DEATH_TEXT[d.deathCause ?? 'energy']} at tick ${d.ticksAlive}`;
      color = C.bad;
    } else {
      status = `tick ${world.tick} · ${d.lastAction ?? '-'} → ${d.lastOutcome ? OUTCOME_TEXT[d.lastOutcome] : '…'}`;
    }
    if (!short) line(`energy ${bar(d.energy / energyMax, 14)} ${d.energy.toFixed(0).padStart(3)} · ♦ ${d.gold}`, d.alive ? C.good : C.bad);
    line(short ? `  ${status} · ♦ ${d.gold}` : status, color);
  }

  private drawBrain(screen: Screen, x: number, y: number, w: number, h: number): void {
    const show = this.showcase!;
    const index = show.run.world.dwarves.length - 1;
    const last = show.run.last[index];
    let row = y;
    screen.text(x, row, `── brain · ${show.names[index] ?? ''} ${'─'.repeat(w)}`.slice(0, w), { fg: C.frame });
    row += 1;
    if (!last) {
      screen.text(x, row, 'waiting for the first tick', { fg: C.muted });
      return;
    }
    const decision = last.decision;
    const max = Math.max(1e-9, ...Array.from(decision.outputs, Math.abs));
    ACTIONS.forEach((action, i) => {
      const chosen = i === decision.actionIndex;
      screen.text(x, row, `${chosen ? '►' : ' '}${action.padEnd(6)}`, { fg: chosen ? C.accent : C.muted, bold: chosen });
      signedBar(screen, x + 8, row, decision.outputs[i]!, max, 20);
      screen.text(x + 30, row, decision.outputs[i]!.toFixed(2).padStart(6), { fg: chosen ? C.text : C.muted });
      row += 1;
    });
    if (decision.trace.kind === 'mlp') {
      const hidden = decision.trace.forward.activations[1]!;
      screen.text(x, row, 'hidden   ', { fg: C.muted });
      const per = Math.max(1, Math.floor((w - 9) / hidden.length));
      Array.from(hidden).forEach((v, i) => screen.text(x + 9 + i * per, row, per > 1 ? '██'.slice(0, per) : '█', { fg: signedRgb(v, 1) }));
      row += 1;
    }
    screen.text(x, row, `why ${decision.action}:`, { fg: C.text });
    row += 1;
    const reasons = explain(decision.trace, decision.actionIndex).slice(0, Math.max(0, y + h - row));
    const rmax = Math.max(1e-9, ...reasons.map((r) => Math.abs(r.value)));
    const brain = show.run.brains[index]!;
    for (const r of reasons) {
      const name = brain.inputLabels[r.input] ?? `in${r.input}`;
      screen.text(x + 1, row, `${r.value >= 0 ? '+' : '−'} ${name.padEnd(13).slice(0, 13)}`, { fg: r.value >= 0 ? [240, 150, 100] : [120, 170, 240] });
      signedBar(screen, x + 18, row, r.value, rmax, 12, true);
      screen.text(x + 31, row, r.value.toFixed(2).padStart(6), { fg: C.muted });
      row += 1;
    }
  }

  private box(screen: Screen, x: number, y: number, w: number, lines: ReadonlyArray<{ text: string; fg?: Rgb; bold?: boolean }>, title: string): void {
    const area = screen.frame(x, y, w + 6, lines.length + 2, title, C.frame, C.title);
    lines.forEach((l, i) => {
      screen.text(area.x - 1, area.y + i, ' '.repeat(w + 1), { fg: C.text, bg: [24, 20, 18] });
      screen.text(area.x, area.y + i, l.text.slice(0, w), { fg: l.fg ?? C.text, bg: [24, 20, 18], bold: l.bold ?? false });
    });
  }

  private drawShop(screen: Screen, x: number, y: number): void {
    const view = this.view!;
    const lines: Array<{ text: string; fg?: Rgb; bold?: boolean }> = [
      { text: `Gold: ${Math.floor(view.gold)} ♦ · the next level costs ${view.gate.cost} ♦`, fg: C.gold, bold: true },
      {
        text: view.council.on
          ? `The council buys on its own (s to stop it)${view.council.context ? ` · now ${CONTEXT_TEXT[view.council.context]}` : ''} · ${view.council.judged} purchases judged so far`
          : 'The council is off (s to turn it on): the shop is yours',
        fg: C.accent,
      },
      { text: '' },
    ];
    let category = '';
    SHOP.forEach((item, i) => {
      if (item.category !== category) {
        category = item.category;
        lines.push({ text: category.toUpperCase(), fg: C.muted });
      }
      const cost = view.prices[item.id];
      const have = view.upgrades[item.id];
      const count = typeof have === 'boolean' ? (have ? 1 : 0) : have;
      const status = cost === null || cost === undefined ? 'taken' : `${cost} ♦`;
      const affordable = cost !== null && cost !== undefined && view.gold >= cost;
      const later = item.usefulFrom > view.frontier ? ` (useful from level ${item.usefulFrom})` : '';
      const owned = item.max > 1 ? ` ${count}/${item.max}` : '';
      // the council's estimate for the current situation: gain in points, and on how many tries it rests
      const e = view.council.estimates[item.id];
      const guess = e ? (e.stale ? `${signed(e.value)} old` : e.n > 0 ? `${signed(e.value)} ×${e.n}` : 'new') : '';
      lines.push({
        text: `${'abcdefghijkl'[i]}  ${(item.name + owned).padEnd(20)} ${status.padStart(7)}  ${guess.padStart(8)}  ${item.description}${later}`,
        fg: cost === null || cost === undefined ? C.muted : affordable ? C.text : [150, 120, 110],
      });
    });
    lines.push({ text: '' }, { text: 'letter to buy · b or esc to close · the column after the price is the council\'s estimate (gain ×tries)', fg: C.muted });
    this.box(screen, x, y, Math.min(screen.width - x - 8, 110), lines, 'shop');
  }

  private drawHall(screen: Screen, x: number, y: number): void {
    const hall = this.view!.hall;
    const lines: Array<{ text: string; fg?: Rgb; bold?: boolean }> = hall.map((e, i) => ({
      text: `${i === this.hallIndex ? '►' : ' '} level ${String(e.level).padStart(2)} · ${e.name.padEnd(20)} generation ${String(e.generation).padStart(5)} · exam ${pct(e.examRate)}`,
      fg: i === this.hallIndex ? C.accent : C.text,
      bold: i === this.hallIndex,
    }));
    lines.push({ text: '' }, { text: '↑↓ choose · enter: race against today\'s champion · esc close', fg: C.muted });
    this.box(screen, x, y, 72, lines, 'hall of fame');
  }

  private drawHelp(screen: Screen, x: number, y: number): void {
    const text = [
      'The mine goes down forever. Each level has a ladder ▼ to find:',
      'the clan trains by itself, generation after generation, until',
      'its dwarves learn to reach it. You decide how to help.',
      '',
      'To descend you need two things: that in the exam (unseen variants)',
      'they reach the ladder often enough, and the gold for the winch.',
      'Then the clan descends by itself (with a you decide, with d).',
      'The clan saves itself and picks up where it left off.',
      '',
      'a           auto descent on/off · d descend (when ready)',
      's           the council buys on its own, learning what helps',
      'b           shop: senses, brain, clan, tools',
      'l           hall of fame: race an ancestor against today\'s champion',
      'g           lesson: you guide a dwarf, the clan learns from you',
      'c           brain of the dwarf on stage (and why it chooses)',
      'space       pause · t turbo (faster generations)',
      '+ / -       scene speed · n next run',
      'Ctrl-L      redraw the screen · q quit (saves)',
      '',
      '☻ dwarf  ▼ ladder  ♦ gold  φ mushroom  ., dirt  # rock',
      '≈ water  % unstable rock  ~ gas  · dwarf trail',
    ];
    this.box(screen, x, y, 70, text.map((t) => ({ text: t })), 'help');
  }

  // -------------------------------------------------------------------------
  // Snapshot (no keyboard or worker): to try out the screen and for tests
  // -------------------------------------------------------------------------

  snapshot(generations: number, ticks: number, width: number, height: number, saved: Clan | null = null): string {
    const clan = saved ?? Clan.create(this.options.seed);
    for (let g = 0; g < generations; g += 1) clan.step();
    this.view = clanView(clan);
    const layout = stageLayout(width, height);
    if (layout) this.stageSize = layout.map;
    this.showcase = this.newShowcase();
    for (let i = 0; i < ticks && this.showcase && !this.showcase.run.done; i += 1) this.stepShow(this.showcase);
    return this.draw(width, height).render();
  }
}

function pct(v: number): string {
  return `${Math.round(v * 100)}%`;
}

const SPARKS = '▁▂▃▄▅▆▇█';

/** The last `width` values (between 0 and 1) as a row of little bars. */
function sparkline(values: readonly number[], width: number): string {
  if (values.length === 0) return '·'.repeat(width);
  const step = Math.max(1, Math.ceil(values.length / width));
  const out: string[] = [];
  for (let i = 0; i < values.length; i += step) {
    const chunk = values.slice(i, i + step);
    const v = chunk.reduce((s, x) => s + x, 0) / chunk.length;
    out.push(SPARKS[Math.min(7, Math.max(0, Math.round(v * 7)))]!);
  }
  return out.slice(-width).join('').padEnd(width, ' ');
}

function wrap(text: string, width: number): string[] {
  const lines: string[] = [''];
  for (const word of text.split(' ')) {
    const candidate = lines.at(-1) ? `${lines.at(-1)} ${word}` : word;
    if (candidate.length > width && lines.at(-1)) lines.push(word);
    else lines[lines.length - 1] = candidate;
  }
  return lines;
}

/** The chronicle, from the most recent line, already split into lines as wide as the panel. */
function chronicleLines(events: readonly ChronicleEvent[], width: number): Array<{ text: string; color: Rgb }> {
  const out: Array<{ text: string; color: Rgb }> = [];
  for (const e of [...events].reverse()) {
    const lines = wrap(`g${e.g} ${e.text}`, width - 1); // continuation lines start with a space
    lines.forEach((l, i) => out.push({ text: i === 0 ? l : ` ${l}`, color: EVENT_COLORS[e.kind] ?? EVENT_COLORS.info }));
  }
  return out;
}
