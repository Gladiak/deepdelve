/**
 * Deep Delve nel terminale: le stesse tre modalità del browser (Evoluzione,
 * Campione, Gioca) con la miniera disegnata nel charset di nodeDwarves e il
 * cervello del nano selezionato riassunto in testo.
 *
 * L'evoluzione gira in un worker_thread (stesso codice del Web Worker),
 * quindi lo schermo resta reattivo anche in turbo.
 */

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { emitKeypressEvents } from 'node:readline';
import { fileURLToPath } from 'node:url';
import { Worker } from 'node:worker_threads';
import { MlpBrain, mlpBrainFromGenome, type Brain, type Decision } from '../agent/brain.ts';
import { explain } from '../agent/explain.ts';
import { nearestGold, readSensors } from '../agent/sensors.ts';
import { ACTIONS, SCENARIOS, scenarioConfig, type Action, type ScenarioId, type SimConfig } from '../config.ts';
import { computeFitness } from '../evo/fitness.ts';
import type { GenerationStats } from '../evo/population.ts';
import { demoInput, ImitationTrainer, type Demo } from '../learn/imitation.ts';
import { toNeatFile } from '../neat/file.ts';
import { NeatBrain } from '../neat/network.ts';
import type { NeatGenerationStats } from '../neat/population.ts';
import { encode } from '../nn/network.ts';
import { loadBrain } from '../sim/brainFile.ts';
import { DEFAULT_CHAMPIONS, genomeName } from '../sim/catalog.ts';
import { episodeStats, Match } from '../sim/evaluate.ts';
import { toGenomeFile, type GenomeMeta } from '../sim/genomeFile.ts';
import type { Algorithm, TopGenome, WorkerRequest, WorkerResponse } from '../sim/protocol.ts';
import { entryBrain, entryDwarf, entryLast, Replay, type ReplayEntry } from '../sim/replay.ts';
import { generateMap } from '../world/mapgen.ts';
import { createWorld, isOver, stepWorld, type DeathCause, type Dwarf, type World } from '../world/world.ts';
import { drawMine, DWARF_COLORS, type MineDwarf } from './mine.ts';
import { Screen, signedRgb, type ColorMode, type Rgb } from './screen.ts';

export type Mode = 'evolve' | 'champion' | 'manual';

export interface AppOptions {
  readonly scenario: ScenarioId;
  readonly mode: Mode;
  readonly algorithm: Algorithm;
  readonly runSeed: number;
  readonly mapSeed: number;
  readonly colorMode: ColorMode;
  /** File di genoma da caricare come campione. */
  readonly genome?: string;
}

const ROOT = join(dirname(fileURLToPath(import.meta.url)), '..', '..');
const SPEEDS = [1, 2, 5, 10, 20, 50, 100, 250];
const TOP_COUNT = 10;

// colori dell'interfaccia (dalla palette di nodeDwarves: cornici grigie, titoli ciano, avvisi gialli)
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

interface Champion {
  readonly name: string;
  readonly file: unknown;
  readonly config: SimConfig;
}

const DEATH_TEXT: Record<DeathCause, string> = { energia: 'sfinito', annegato: 'annegato', crollo: 'sepolto' };
const OUTCOME_TEXT: Record<string, string> = {
  move: 'si sposta',
  eat: 'mangia un fungo',
  swim: 'nuota',
  dig: 'scava',
  'dig-gold': 'scava oro!',
  'dig-unstable': 'scava roccia instabile!',
  bump: 'sbatte sul bedrock',
  idle: 'resta fermo',
  dead: 'morto',
};

export class TerminalApp {
  private scenario: ScenarioId;
  private mode: Mode;
  private algorithm: Algorithm;
  private runSeed: number;
  private mapSeed: number;
  private readonly colorMode: ColorMode;

  private playing = true;
  private speedIndex = 4;
  private accumulator = 0;
  private message = '';
  private messageBad = false;
  private help = false;

  // evoluzione
  private worker: Worker | null = null;
  private awaitingReady = true;
  private workerBusy = false;
  private turboLeft = 0;
  private history: GenerationStats[] = [];
  private lastStats: GenerationStats | null = null;
  private lastTop: readonly TopGenome[] = [];
  private evolveReplay: Replay | null = null;
  private evolveSelected = 0;

  // campione
  private catalog: Champion[] = [];
  private champion: Champion | null = null;
  private championReplay: Replay | null = null;
  private championSelected = 0;
  private arena = false;

  // gioco manuale
  private manualWorld: World | null = null;
  private shadow: Brain | null = null;
  private shadowDecision: Decision | null = null;
  private recording = false;
  private demos: Demo[] = [];
  private previousAction: number | null = null;
  private training = false;

  private timer: NodeJS.Timeout | null = null;
  private lastFrame = performance.now();

  constructor(options: AppOptions) {
    this.scenario = options.scenario;
    this.mode = options.mode;
    this.algorithm = options.algorithm;
    this.runSeed = options.runSeed;
    this.mapSeed = options.mapSeed;
    this.colorMode = options.colorMode;
    this.loadCatalog();
    if (options.genome) {
      const champion = this.championFromFile(options.genome);
      this.catalog.push(champion);
      this.scenario = champion.config.scenario;
      this.champion = champion;
    }
    this.champion ??= this.defaultChampion();
  }

  // -------------------------------------------------------------------------
  // Avvio e chiusura
  // -------------------------------------------------------------------------

  start(): void {
    const stdin = process.stdin;
    emitKeypressEvents(stdin);
    stdin.setRawMode(true);
    stdin.resume();
    stdin.on('keypress', (str: string | undefined, key: { name?: string; ctrl?: boolean; shift?: boolean; sequence?: string }) =>
      this.onKey(str ?? '', key ?? {}),
    );
    process.stdout.write('\x1b[?1049h\x1b[?25l\x1b[2J'); // schermo alternativo, cursore nascosto
    process.stdout.on('resize', () => process.stdout.write('\x1b[2J'));
    process.on('exit', () => this.restoreTerminal());
    this.startWorker();
    this.startRun();
    this.enterMode(this.mode);
    this.timer = setInterval(() => this.frame(), 33);
  }

  private restoreTerminal(): void {
    process.stdout.write('\x1b[0m\x1b[?25h\x1b[?1049l');
    if (process.stdin.isTTY) process.stdin.setRawMode(false);
  }

  private quit(): void {
    if (this.timer) clearInterval(this.timer);
    void this.worker?.terminate();
    this.restoreTerminal();
    process.exit(0);
  }

  /** Una sola schermata su stdout, senza tastiera (per provare l'interfaccia o in CI). */
  snapshot(ticks: number, width: number, height: number): string {
    this.enterMode(this.mode);
    if (this.mode === 'evolve') {
      // senza worker: una generazione valutata subito
      this.lastTop = [];
      this.message = 'istantanea: per l\'evoluzione dal vivo avvia senza --snapshot';
    }
    const replay = this.currentReplay();
    for (let i = 0; i < ticks; i += 1) {
      if (this.mode === 'manual' && this.manualWorld && !isOver(this.manualWorld)) {
        const action = this.shadowDecision?.action ?? 'IDLE';
        stepWorld(this.manualWorld, [action]);
        this.thinkShadow();
      } else {
        replay?.step();
      }
    }
    return this.draw(width, height).render();
  }

  // -------------------------------------------------------------------------
  // Genomi
  // -------------------------------------------------------------------------

  private loadCatalog(): void {
    const dir = join(ROOT, 'genomes');
    for (const file of readdirSync(dir).filter((f) => f.endsWith('.json')).sort()) {
      try {
        this.catalog.push(this.championFromFile(join(dir, file)));
      } catch {
        // un file non valido non deve impedire l'avvio
      }
    }
  }

  private championFromFile(path: string): Champion {
    const data: unknown = JSON.parse(readFileSync(path, 'utf8'));
    const loaded = loadBrain(data);
    return { name: genomeName(path), file: data, config: loaded.config };
  }

  private defaultChampion(): Champion {
    const name = genomeName(DEFAULT_CHAMPIONS[this.scenario]);
    return this.catalog.find((c) => c.name === name) ?? this.catalog.find((c) => c.config.scenario === this.scenario)!;
  }

  private championBrain(champion: Champion): Brain {
    return loadBrain(champion.file).brain;
  }

  private config(): SimConfig {
    return scenarioConfig(this.scenario);
  }

  // -------------------------------------------------------------------------
  // Evoluzione (worker_thread)
  // -------------------------------------------------------------------------

  private startWorker(): void {
    this.worker = new Worker(new URL('./evolveWorker.ts', import.meta.url));
    this.worker.on('message', (message: WorkerResponse) => this.onWorker(message));
    this.worker.on('error', (error: Error) => this.say(`Errore nel worker: ${error.message}`, true));
  }

  private send(message: WorkerRequest): void {
    this.worker?.postMessage(message);
  }

  private onWorker(message: WorkerResponse): void {
    switch (message.type) {
      case 'ready':
        this.awaitingReady = false;
        this.workerBusy = false;
        this.requestGenerations(1);
        break;
      case 'generation':
        if (this.awaitingReady) return;
        this.history.push(message.stats);
        this.lastStats = message.stats;
        if (this.turboLeft > 0) this.turboLeft -= 1;
        break;
      case 'done':
        if (this.awaitingReady) return;
        this.workerBusy = false;
        this.turboLeft = 0;
        this.lastTop = message.top;
        this.lastStats = message.stats;
        this.evolveReplay = this.buildEvolveReplay(message.stats, message.top);
        this.evolveSelected = 0;
        this.playing = true;
        if (message.stopped) this.say(`Turbo interrotto alla generazione ${message.stats.generation}.`);
        break;
      case 'error':
        this.workerBusy = false;
        this.say(`Errore nel worker: ${message.message}`, true);
        break;
    }
  }

  private startRun(): void {
    this.awaitingReady = true;
    this.workerBusy = true;
    this.history = [];
    this.lastStats = null;
    this.lastTop = [];
    this.evolveReplay = null;
    this.send({ type: 'init', runSeed: this.runSeed, scenario: this.scenario, algorithm: this.algorithm });
  }

  private requestGenerations(count: number): void {
    if (this.workerBusy || this.awaitingReady) return;
    this.workerBusy = true;
    this.turboLeft = count > 1 ? count : 0;
    this.send({ type: 'run', generations: count, topCount: TOP_COUNT });
  }

  // -------------------------------------------------------------------------
  // Repliche
  // -------------------------------------------------------------------------

  private brainFromTop(top: TopGenome, cfg: SimConfig): Brain {
    return top.kind === 'neat' ? new NeatBrain(top.neat, cfg) : mlpBrainFromGenome(top.genome, cfg);
  }

  private buildEvolveReplay(stats: GenerationStats, top: readonly TopGenome[]): Replay {
    const cfg = this.config();
    const map = generateMap(stats.mapSeeds[0] ?? 0, cfg.world, cfg.map);
    return new Replay(
      map,
      top.map((t, i) => ({ label: `#${i + 1}`, match: new Match(map, [this.brainFromTop(t, cfg)], cfg), slot: 0, evaluatedFitness: t.fitness })),
    );
  }

  private buildChampionReplay(): Replay {
    const champion = this.champion!;
    const cfg = champion.config;
    const map = generateMap(this.mapSeed, cfg.world, cfg.map);
    const contestants: Array<{ label: string; brain: Brain; sensors: SimConfig['sensors']; fitness?: number }> = [
      { label: champion.name, brain: this.championBrain(champion), sensors: cfg.sensors },
    ];
    if (this.lastStats && cfg.scenario === this.scenario) {
      const evoConfig = this.config();
      this.lastTop.slice(0, 3).forEach((t, i) =>
        contestants.push({ label: `Gen ${this.lastStats!.generation} #${i + 1}`, brain: this.brainFromTop(t, evoConfig), sensors: evoConfig.sensors, fitness: t.fitness }),
      );
    }
    const withFitness = (c: (typeof contestants)[number]): { evaluatedFitness?: number } =>
      c.fitness === undefined ? {} : { evaluatedFitness: c.fitness };
    if (this.arena) {
      const match = new Match(map, contestants.map((c) => c.brain), cfg, contestants.map((c) => c.sensors));
      return new Replay(map, contestants.map((c, slot) => ({ label: c.label, match, slot, ...withFitness(c) })));
    }
    return new Replay(
      map,
      contestants.map((c) => ({ label: c.label, match: new Match(map, [c.brain], cfg, [c.sensors]), slot: 0, ...withFitness(c) })),
    );
  }

  private restartChampion(): void {
    this.championReplay = this.buildChampionReplay();
    this.championSelected = 0;
    this.playing = true;
  }

  private currentReplay(): Replay | null {
    return this.mode === 'evolve' ? this.evolveReplay : this.mode === 'champion' ? this.championReplay : null;
  }

  private selectedIndex(): number {
    return this.mode === 'evolve' ? this.evolveSelected : this.championSelected;
  }

  private selectedEntry(): ReplayEntry | null {
    return this.currentReplay()?.entries[this.selectedIndex()] ?? null;
  }

  // -------------------------------------------------------------------------
  // Gioco manuale
  // -------------------------------------------------------------------------

  private startManual(): void {
    const cfg = this.config();
    this.manualWorld = createWorld(generateMap(this.mapSeed, cfg.world, cfg.map), 1, cfg.world);
    this.previousAction = null;
    this.shadow = this.championBrain(this.defaultChampion());
    this.shadow.reset();
    this.thinkShadow();
  }

  private thinkShadow(): void {
    const world = this.manualWorld;
    const dwarf = world?.dwarves[0];
    this.shadowDecision = world && dwarf?.alive && this.shadow ? this.shadow.think(readSensors(world, dwarf, this.config().sensors)) : null;
  }

  private playManual(action: Action): void {
    const world = this.manualWorld;
    if (!world || isOver(world)) return;
    const index = ACTIONS.indexOf(action);
    const dwarf = world.dwarves[0]!;
    if (this.recording && dwarf.alive) {
      const input = demoInput(readSensors(world, dwarf, this.config().sensors), this.previousAction, this.config().sensors.MEMORY);
      this.demos.push({ input: Array.from(input), action: index });
    }
    stepWorld(world, [action]);
    this.previousAction = index;
    this.thinkShadow();
  }

  private trainStudent(): void {
    if (this.training) return;
    if (this.demos.length === 0) {
      this.say('Nessuna mossa registrata: premi o per registrare, poi gioca.', true);
      return;
    }
    const cfg = this.config();
    const trainer = new ImitationTrainer(this.demos, cfg, { epochs: 80, seed: this.demos.length });
    this.training = true;
    this.recording = false;
    const step = (): void => {
      const report = trainer.train(4);
      if (report) this.say(`Allievo: epoca ${report.epoch}/80 · imita le tue mosse nel ${(report.accuracy * 100).toFixed(0)}% dei casi`);
      if (!trainer.done) {
        setImmediate(step);
        return;
      }
      this.training = false;
      const meta: GenomeMeta = { savedAt: new Date().toISOString(), note: `imitation learning da ${this.demos.length} mosse` };
      const file = toGenomeFile(encode(trainer.network), trainer.network.shape, meta, cfg.scenario, cfg.sensors.MEMORY, cfg.sensors.VIEW);
      const student: Champion = { name: 'Allievo (tue mosse)', file, config: cfg };
      this.catalog = [...this.catalog.filter((c) => c.name !== student.name), student];
      this.champion = student;
      this.enterMode('champion');
      this.restartChampion();
      this.say(`Allievo addestrato su ${this.demos.length} mosse. Eccolo all'opera.`);
    };
    step();
  }

  // -------------------------------------------------------------------------
  // Tastiera
  // -------------------------------------------------------------------------

  private enterMode(mode: Mode): void {
    this.mode = mode;
    if (mode === 'champion' && !this.championReplay) this.restartChampion();
    if (mode === 'manual' && !this.manualWorld) this.startManual();
  }

  private setScenario(scenario: ScenarioId): void {
    this.scenario = scenario;
    if (this.champion?.config.scenario !== scenario) this.champion = this.defaultChampion();
    this.championReplay = null;
    this.manualWorld = null;
    this.demos = [];
    this.recording = false;
    this.startRun();
    this.enterMode(this.mode);
    this.say(`Scenario: ${SCENARIOS[scenario].name} (${SCENARIOS[scenario].description}).`);
  }

  private say(text: string, bad = false): void {
    this.message = text;
    this.messageBad = bad;
  }

  private onKey(str: string, key: { name?: string; ctrl?: boolean; shift?: boolean }): void {
    if ((key.ctrl && key.name === 'c') || str === 'q') {
      this.quit();
      return;
    }
    if (str === '?' || str === 'h') {
      this.help = !this.help;
      return;
    }
    if (str === '1') return this.enterMode('evolve');
    if (str === '2') return this.enterMode('champion');
    if (str === '3') return this.enterMode('manual');
    if (str === 'p') return this.setScenario(this.scenario === 'classic' ? 'deep' : 'classic');
    if (str === '+' || str === '=') {
      this.speedIndex = Math.min(SPEEDS.length - 1, this.speedIndex + 1);
      return;
    }
    if (str === '-') {
      this.speedIndex = Math.max(0, this.speedIndex - 1);
      return;
    }

    if (this.mode === 'manual') {
      const moves: Record<string, Action> = { up: 'UP', down: 'DOWN', left: 'LEFT', right: 'RIGHT', w: 'UP', s: 'DOWN', a: 'LEFT', d: 'RIGHT', space: 'IDLE' };
      const action = moves[key.name ?? ''];
      if (action) return this.playManual(action);
      if (str === 'r') return this.startManual();
      if (str === 'm') {
        this.mapSeed += 1;
        return this.startManual();
      }
      if (str === 'o') {
        this.recording = !this.recording;
        return this.say(this.recording ? 'Registro le tue mosse: gioca!' : `Registrazione ferma: ${this.demos.length} mosse.`);
      }
      if (str === 'l') return this.trainStudent();
      return;
    }

    // Evoluzione e Campione
    const replay = this.currentReplay();
    const count = replay?.entries.length ?? 0;
    if (key.name === 'space') {
      if (replay?.done && this.mode === 'champion') return this.restartChampion();
      this.playing = !this.playing;
      return;
    }
    if (str === '.') {
      this.playing = false;
      replay?.step();
      return;
    }
    if ((key.name === 'down' || key.name === 'tab') && count > 0) return this.select((this.selectedIndex() + 1) % count);
    if (key.name === 'up' && count > 0) return this.select((this.selectedIndex() - 1 + count) % count);
    if (str === 'w') return this.saveSelected();

    if (this.mode === 'evolve') {
      if (str === 'g') return this.requestGenerations(1);
      if (str === 't') {
        this.requestGenerations(50);
        return this.say('Turbo: 50 generazioni nel worker…');
      }
      if (str === 'x') return this.send({ type: 'stop' });
      if (str === 'r') {
        this.runSeed += 1;
        this.startRun();
        return this.say(`Nuova run con seed ${this.runSeed}.`);
      }
      if (str === 'a') {
        this.algorithm = this.algorithm === 'mlp' ? 'neat' : 'mlp';
        this.startRun();
        return this.say(`Algoritmo: ${this.algorithm === 'neat' ? 'NEAT' : 'rete a strati'}.`);
      }
    } else {
      if (str === 'm') {
        this.mapSeed += 1;
        return this.restartChampion();
      }
      if (str === 'c') {
        const options = this.catalog.filter((c) => c.config.scenario === this.scenario);
        const next = options[(options.indexOf(this.champion!) + 1) % options.length]!;
        this.champion = next;
        this.restartChampion();
        return this.say(`Genoma: ${next.name}.`);
      }
      if (str === 'i') {
        this.arena = !this.arena;
        this.restartChampion();
        return this.say(this.arena ? 'Tutti nella stessa miniera.' : 'Ognuno nella sua copia della mappa.');
      }
    }
  }

  private select(index: number): void {
    if (this.mode === 'evolve') this.evolveSelected = index;
    else this.championSelected = index;
  }

  private saveSelected(): void {
    const entry = this.selectedEntry();
    const brain = entry ? entryBrain(entry) : null;
    if (!entry || !(brain instanceof MlpBrain || brain instanceof NeatBrain)) return;
    const cfg = entry.match.config;
    const generation = this.mode === 'evolve' ? this.lastStats?.generation : undefined;
    const meta: GenomeMeta = {
      savedAt: new Date().toISOString(),
      note: entry.label,
      ...(this.mode === 'evolve' ? { runSeed: this.runSeed } : {}),
      ...(generation === undefined ? {} : { generation }),
      ...(entry.evaluatedFitness === undefined ? {} : { fitness: entry.evaluatedFitness }),
    };
    const data =
      brain instanceof NeatBrain
        ? toNeatFile(brain.genome, cfg, meta)
        : toGenomeFile(encode(brain.network), brain.network.shape, meta, cfg.scenario, cfg.sensors.MEMORY, cfg.sensors.VIEW);
    const dir = join(ROOT, 'genomes', 'salvati');
    mkdirSync(dir, { recursive: true });
    const name = `${cfg.scenario}-${brain.kind}-${generation === undefined ? 'campione' : `seed${this.runSeed}-gen${generation}`}-${entry.label.replace(/[^a-z0-9]+/gi, '-')}.json`;
    writeFileSync(join(dir, name), `${JSON.stringify(data)}\n`);
    this.say(`Salvato in genomes/salvati/${name}`);
  }

  // -------------------------------------------------------------------------
  // Ciclo e disegno
  // -------------------------------------------------------------------------

  private frame(): void {
    const now = performance.now();
    const dt = Math.min(0.25, (now - this.lastFrame) / 1000);
    this.lastFrame = now;
    const replay = this.currentReplay();
    if (this.playing && replay) {
      if (!replay.done) {
        this.accumulator += dt * (SPEEDS[this.speedIndex] ?? 20);
        const ticks = Math.min(500, Math.floor(this.accumulator));
        this.accumulator -= ticks;
        for (let i = 0; i < ticks && !replay.done; i += 1) replay.step();
      } else {
        this.accumulator = 0;
        if (this.mode === 'evolve') this.requestGenerations(1);
        else this.playing = false;
      }
    }
    const width = process.stdout.columns ?? 120;
    const height = process.stdout.rows ?? 40;
    process.stdout.write(this.draw(width, height).render());
  }

  private draw(width: number, height: number): Screen {
    const cfg = this.config();
    const mapW = cfg.world.WIDTH;
    const mapH = cfg.world.HEIGHT;
    const screen = new Screen(width, height, this.colorMode);
    const layout = chooseLayout(width, height, mapW, mapH);
    if (!layout) {
      screen.text(1, 1, 'Deep Delve', { fg: C.title, bold: true });
      screen.text(1, 3, `Il terminale è ${width}×${height}: servono almeno ${mapW + 2 + MIN_PANEL}×${mapH} caratteri.`, { fg: C.warn });
      screen.text(1, 4, 'Allarga la finestra o riduci il carattere (q per uscire).', { fg: C.muted });
      return screen;
    }
    const { cellWidth, framed, panelW } = layout;

    let area = { x: 0, y: 0, w: width, h: height };
    if (framed) {
      const title = `Deep Delve · ${SCENARIOS[this.scenario].name} · ${['1 Evoluzione', '2 Campione', '3 Gioca'][['evolve', 'champion', 'manual'].indexOf(this.mode)]}`;
      area = screen.frame(0, 0, mapW * cellWidth + 2 + panelW + 8, mapH + 4, title, C.frame, C.title);
    }
    const mapLeft = area.x;
    const panelX = mapLeft + mapW * cellWidth + 2;
    for (let y = area.y; y < area.y + area.h; y += 1) screen.text(panelX - 2, y, '│', { fg: C.frame });

    this.drawMineArea(screen, mapLeft, area.y, cellWidth);
    // sotto la mappa, se c'è posto: i tasti, su due righe se serve
    const keys = this.keysLines(mapW * cellWidth);
    keys.forEach((k, i) => {
      if (area.y + mapH + i < area.y + area.h) screen.text(mapLeft, area.y + mapH + i, k, { fg: C.muted });
    });

    this.drawPanel(screen, panelX, area.y, panelW, area.h - 2, !framed);
    // in fondo al pannello: l'ultimo messaggio, su due righe
    if (this.message) {
      const words = this.message.split(' ');
      const lines: string[] = [''];
      for (const word of words) {
        if ((lines.at(-1)! + ' ' + word).trim().length > panelW) lines.push(word);
        else lines[lines.length - 1] = (lines.at(-1)! + ' ' + word).trim();
      }
      lines.slice(0, 2).forEach((l, i) => screen.text(panelX, area.y + area.h - 2 + i, l, { fg: this.messageBad ? C.bad : C.warn }));
    }
    if (this.help) this.drawHelp(screen, mapLeft + 2, area.y + 1);
    return screen;
  }

  private drawMineArea(screen: Screen, left: number, top: number, cellWidth: 1 | 2): void {
    if (this.mode === 'manual') {
      const world = this.manualWorld;
      if (!world) return;
      const d = world.dwarves[0]!;
      drawMine(screen, left, top, world.grid, [{ x: d.x, y: d.y, alive: d.alive, selected: true, ghost: false, color: DWARF_COLORS[0]! }], this.overlayFor(world, d, this.config().sensors.GOLD_SENSE_RADIUS), cellWidth);
      return;
    }
    const replay = this.currentReplay();
    const entry = this.selectedEntry();
    if (!replay || !entry) {
      screen.text(left + 2, top + 2, 'In attesa della prima generazione…', { fg: C.muted });
      return;
    }
    const dwarves: MineDwarf[] = replay.entries.map((e, i) => {
      const d = entryDwarf(e);
      return {
        x: d.x,
        y: d.y,
        alive: d.alive,
        selected: e === entry,
        ghost: e.match !== entry.match,
        color: replay.shared ? DWARF_COLORS[i % DWARF_COLORS.length]! : DWARF_COLORS[e === entry ? 0 : 1]!,
      };
    });
    const selected = entryDwarf(entry);
    drawMine(screen, left, top, entry.match.world.grid, dwarves, this.overlayFor(entry.match.world, selected, entry.match.sensors[entry.slot]!.GOLD_SENSE_RADIUS), cellWidth);
  }

  private overlayFor(world: World, dwarf: Dwarf, radius: number): Parameters<typeof drawMine>[5] {
    return {
      visited: dwarf.visited,
      from: dwarf,
      gold: dwarf.alive ? nearestGold(world.grid, dwarf, radius) : null,
      collapses: world.pendingCollapses.map((c) => ({ x: c.x, y: c.y, ticksLeft: c.at - world.tick + 1 })),
      collapseRadius: world.config.COLLAPSE_RADIUS,
    };
  }

  private keysLines(width: number): string[] {
    const common = ['1/2/3 modalità', 'p scenario', '+/- velocità', '? aiuto', 'q esci'];
    const specific =
      this.mode === 'manual'
        ? ['frecce/WASD muovi e scava', 'spazio fermo', 'r ricomincia', 'm mappa', 'o registra', 'l allievo']
        : this.mode === 'evolve'
          ? ['spazio pausa', '. passo', '↑↓ nano', 'g +1 gen', 't turbo', 'x stop', 'a algoritmo', 'r nuova run', 'w salva']
          : ['spazio pausa', '. passo', '↑↓ nano', 'c genoma', 'i stessa miniera', 'm mappa', 'w salva'];
    const lines: string[] = [''];
    for (const item of [...specific, ...common]) {
      const next = lines.at(-1) ? `${lines.at(-1)} · ${item}` : item;
      if (next.length > width && lines.at(-1)) lines.push(item);
      else lines[lines.length - 1] = next;
    }
    return lines.slice(0, 2);
  }

  // --- pannello di destra ---

  private drawPanel(screen: Screen, x: number, y: number, w: number, h: number, compact: boolean): void {
    let row = y;
    const line = (text: string, fg: Rgb = C.text, bold = false): void => {
      if (row < y + h) screen.text(x, row, text.slice(0, w), { fg, bold });
      row += 1;
    };
    if (compact) {
      // senza cornice manca il titolo: lo mettiamo qui
      line(`${SCENARIOS[this.scenario].name} · ${['1 Evoluzione', '2 Campione', '3 Gioca'][['evolve', 'champion', 'manual'].indexOf(this.mode)]} · ? aiuto`, C.title, true);
    }
    const rule = (label: string): void => {
      screen.text(x, row, `── ${label} ${'─'.repeat(Math.max(0, w - label.length - 4))}`.slice(0, w), { fg: C.frame });
      row += 1;
    };

    // intestazione della modalità
    const speed = `${SPEEDS[this.speedIndex]} tick/s${this.playing ? '' : ' · pausa'}`;
    if (this.mode === 'evolve') {
      const algo = this.algorithm === 'neat' ? 'NEAT' : 'rete a strati';
      const busy = this.turboLeft > 0 ? ` · turbo ${this.turboLeft}` : this.workerBusy ? ' · calcolo…' : '';
      line(`${algo} · seed ${this.runSeed} · gen ${this.lastStats?.generation ?? '-'}${busy}`, C.title, true);
    } else if (this.mode === 'champion') {
      line(`${this.champion?.name ?? ''}${this.arena ? ' · arena' : ''}`, C.title, true);
    } else {
      line(`Gioca · mappa ${this.mapSeed}${this.recording ? ' · ● REC' : ''} · ${this.demos.length} mosse`, this.recording ? C.bad : C.title, true);
    }
    line(this.mode === 'manual' ? `allievo: o registra, l addestra` : `${speed} · mappa ${this.currentReplay()?.map.seed ?? '-'}`, C.muted);

    // nano selezionato
    const { dwarf, label, tick, cfg, decision, brain } = this.selectedInfo();
    rule(label || 'nano');
    if (dwarf) {
      const energyBar = bar(dwarf.energy / cfg.world.START_ENERGY, 16);
      line(`energia ${energyBar} ${dwarf.alive ? dwarf.energy.toFixed(0).padStart(3) : DEATH_TEXT[dwarf.deathCause ?? 'energia']}`, dwarf.alive ? C.good : C.bad);
      const fit = computeFitness(episodeStats(dwarf), cfg.fitness);
      line(`♦ ${dwarf.gold}  esplorate ${dwarf.uniqueVisited}  φ ${dwarf.mushroomsEaten}  fit ${fit.toFixed(1)}`, C.text);
      const outcome = dwarf.lastOutcome ? OUTCOME_TEXT[dwarf.lastOutcome] : '';
      line(`tick ${tick}/${cfg.world.MAX_TICKS}${dwarf.lastAction ? ` · ${dwarf.lastAction} → ${outcome}` : ''}`, C.muted);
    } else {
      line('—', C.muted);
      row += 2;
    }

    // cervello
    rule(brain ? `cervello · ${brain.kind === 'neat' ? 'NEAT' : 'rete a strati'}` : 'cervello');
    if (brain && decision) {
      const max = Math.max(1e-9, ...Array.from(decision.outputs, Math.abs));
      ACTIONS.forEach((action, i) => {
        const v = decision.outputs[i]!;
        const chosen = i === decision.actionIndex;
        const mark = chosen ? '►' : ' ';
        screen.text(x, row, `${mark}${action.padEnd(6)}`, { fg: chosen ? C.accent : C.muted, bold: chosen });
        signedBar(screen, x + 8, row, v, max, 20);
        screen.text(x + 30, row, v.toFixed(2).padStart(6), { fg: chosen ? C.text : C.muted });
        row += 1;
      });
      // strato nascosto (rete a strati) o dimensioni del grafo (NEAT)
      if (decision.trace.kind === 'mlp') {
        const hidden = decision.trace.forward.activations[1]!;
        screen.text(x, row, 'nascosto ', { fg: C.muted });
        Array.from(hidden).forEach((v, i) => screen.text(x + 9 + i * 2, row, '██', { fg: signedRgb(v, 1) }));
        row += 1;
      } else {
        const hiddenCount = decision.trace.nodes.filter((n) => n.kind === 'hidden').length;
        line(`grafo: ${hiddenCount} neuroni nascosti, ${decision.trace.edges.length} connessioni`, C.muted);
      }
      // perché: gli input che hanno spinto di più l'azione scelta
      line(`perché ${decision.action}:`, C.text);
      const reasons = explain(decision.trace, decision.actionIndex).slice(0, 4);
      const rmax = Math.max(1e-9, ...reasons.map((r) => Math.abs(r.value)));
      for (const r of reasons) {
        const name = brain.inputLabels[r.input] ?? `in${r.input}`;
        screen.text(x + 1, row, `${r.value >= 0 ? '+' : '−'} ${name.padEnd(13).slice(0, 13)}`, { fg: r.value >= 0 ? [240, 150, 100] : [120, 170, 240] });
        signedBar(screen, x + 18, row, r.value, rmax, 12, true);
        screen.text(x + 31, row, r.value.toFixed(2).padStart(6), { fg: C.muted });
        row += 1;
      }
      row += 4 - reasons.length;
    } else {
      line(brain ? 'in attesa del primo tick' : '—', C.muted);
      row += 10;
    }

    // elenco dei nani: due colonne se c'è posto, e solo le righe che entrano
    const replay = this.currentReplay();
    if (this.mode !== 'manual' && replay) {
      rule(replay.shared ? 'nella stessa miniera' : 'nani');
      const columns = w >= 42 ? 2 : 1;
      const colW = Math.floor(w / columns);
      const reserved = this.mode === 'evolve' ? 5 : 0; // il grafico della fitness
      const maxRows = Math.max(1, y + h - row - reserved);
      const rows = Math.min(maxRows, Math.ceil(replay.entries.length / columns));
      const perPage = rows * columns;
      const first = Math.floor(this.selectedIndex() / perPage) * perPage; // la "pagina" con il selezionato
      replay.entries.slice(first, first + perPage).forEach((e, k) => {
        const i = first + k;
        const d = entryDwarf(e);
        const col = Math.floor(k / rows);
        const selected = i === this.selectedIndex();
        const color = replay.shared ? DWARF_COLORS[i % DWARF_COLORS.length]! : selected ? C.accent : C.text;
        const text = `${selected ? '►' : ' '}${d.alive ? '☻' : 'x'} ${e.label.slice(0, colW - 9).padEnd(colW - 9)} ♦${d.gold}`;
        screen.text(x + col * colW, row + (k % rows), text.slice(0, colW - 1), { fg: d.alive ? color : C.muted, bold: selected });
      });
      row += rows;
    }

    // fitness per generazione
    if (this.mode === 'evolve' && row < y + h - 1) {
      rule('fitness');
      const s = this.lastStats;
      if (s) {
        line(`max ${s.max.toFixed(1)}  media ${s.mean.toFixed(1)}  oro ${s.bestGold.toFixed(1)}`, C.text);
        if ('species' in s) {
          const n = s as NeatGenerationStats;
          line(`specie ${n.species} · nascosti ${n.bestHidden} · conn. ${n.bestConnections}`, C.muted);
        }
        const points = this.history.slice(-(w - 5));
        const all = points.flatMap((p) => [p.max, p.mean]);
        const lo = Math.min(...all);
        const hi = Math.max(...all);
        if (row < y + h) {
          screen.text(x, row, 'max ', { fg: C.muted });
          screen.text(x + 4, row, sparkline(points.map((p) => p.max), lo, hi), { fg: [240, 132, 74] });
          row += 1;
        }
        if (row < y + h) {
          screen.text(x, row, 'med ', { fg: C.muted });
          screen.text(x + 4, row, sparkline(points.map((p) => p.mean), lo, hi), { fg: C.accent });
          row += 1;
        }
      } else {
        line('in attesa della prima generazione…', C.muted);
      }
    }
  }

  private selectedInfo(): { dwarf: Dwarf | null; label: string; tick: number; cfg: SimConfig; decision: Decision | null; brain: Brain | null } {
    if (this.mode === 'manual') {
      const world = this.manualWorld;
      return {
        dwarf: world?.dwarves[0] ?? null,
        label: `tu · ${genomeName(DEFAULT_CHAMPIONS[this.scenario])} al tuo posto`,
        tick: world?.tick ?? 0,
        cfg: this.config(),
        decision: this.shadowDecision,
        brain: this.shadow,
      };
    }
    const entry = this.selectedEntry();
    if (!entry) return { dwarf: null, label: '', tick: 0, cfg: this.config(), decision: null, brain: null };
    const last = entryLast(entry);
    return {
      dwarf: entryDwarf(entry),
      label: entry.label,
      tick: entry.match.world.tick,
      cfg: entry.match.config,
      decision: last?.decision ?? null,
      brain: entryBrain(entry),
    };
  }

  private drawHelp(screen: Screen, x: number, y: number): void {
    const lines = [
      'Deep Delve nel terminale',
      '',
      '1 Evoluzione  la popolazione evolve; si rigiocano i 10 migliori',
      '2 Campione    un genoma salvato, da solo o in arena',
      '3 Gioca       guidi tu; il campione suggerisce la sua mossa',
      '',
      'p             scenario classico / profondo',
      '+ / -         velocità della replica',
      'spazio  .     pausa, un tick alla volta',
      '↑ ↓ tab       scegli il nano da osservare',
      'g t x         +1 generazione, turbo (50), stop',
      'a r           algoritmo (rete a strati/NEAT), nuova run',
      'c i m         altro genoma, stessa miniera, nuova mappa',
      'w             salva il genoma del nano in genomes/salvati/',
      'o l           registra le tue mosse, addestra l\'allievo',
      '',
      '☻ nano  · galleria  ░ terra  ▓ roccia  █ bedrock',
      '♦ oro  φ fungo  ≈ acqua  ▒ roccia instabile  x morto',
      '',
      '? chiude questo aiuto',
    ];
    const w = Math.max(...lines.map((l) => l.length)) + 4;
    const area = screen.frame(x, y, w + 6, lines.length + 2, 'aiuto', C.frame, C.title);
    for (let i = 0; i < area.h; i += 1) screen.text(area.x - 1, area.y + i, ' '.repeat(w), { fg: C.text, bg: [24, 20, 18] });
    lines.forEach((l, i) => screen.text(area.x, area.y + i, l, { fg: i === 0 ? C.title : C.text, bg: [24, 20, 18], bold: i === 0 }));
  }
}

function bar(fraction: number, width: number): string {
  const filled = Math.round(Math.max(0, Math.min(1, fraction)) * width);
  return '█'.repeat(filled) + '░'.repeat(width - filled);
}

/** Barra con il centro allo zero: verso destra se positivo, verso sinistra se negativo. */
function signedBar(screen: Screen, x: number, y: number, value: number, max: number, width: number, fromLeft = false): void {
  const color = signedRgb(value, max);
  if (fromLeft) {
    const n = Math.max(1, Math.round((Math.abs(value) / max) * width));
    screen.text(x, y, '█'.repeat(n), { fg: color });
    return;
  }
  const half = Math.floor(width / 2);
  const n = Math.round((Math.min(Math.abs(value), max) / max) * half);
  screen.text(x, y, '·'.repeat(width), { fg: [70, 62, 56] });
  screen.text(x + half, y, '│', { fg: [110, 100, 92] });
  if (value >= 0) screen.text(x + half + 1, y, '█'.repeat(Math.min(n, half - 1)), { fg: color });
  else screen.text(x + half - n, y, '█'.repeat(n), { fg: color });
}

const SPARKS = '▁▂▃▄▅▆▇█';

function sparkline(values: readonly number[], lo: number, hi: number): string {
  if (values.length === 0) return '';
  const span = hi - lo || 1;
  return values.map((v) => SPARKS[Math.min(7, Math.max(0, Math.round(((v - lo) / span) * 7)))]).join('');
}

const MIN_PANEL = 36;
const MAX_PANEL = 44;

/**
 * Sceglie come disegnare in base alle dimensioni del terminale: con la
 * cornice di nodeDwarves se ci sono abbastanza righe, celle della mappa
 * larghe 2 caratteri se c'è abbastanza spazio, pannello largo quanto resta.
 */
export function chooseLayout(width: number, height: number, mapW: number, mapH: number): { cellWidth: 1 | 2; framed: boolean; panelW: number } | null {
  if (height < mapH) return null;
  const framedOptions = height >= mapH + 4 ? [true, false] : [false];
  for (const framed of framedOptions) {
    for (const cellWidth of [2, 1] as const) {
      const avail = width - (framed ? 8 : 0) - mapW * cellWidth - 2;
      if (avail >= MIN_PANEL) return { cellWidth, framed, panelW: Math.min(MAX_PANEL, avail) };
    }
  }
  return null;
}
