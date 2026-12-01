/**
 * Browser entry point: wires together simulation, Worker and panels.
 *
 * Three modes, in each of the two scenarios (classic and deep):
 *   - Evolve: the Worker evolves the population; here the 10 best of the
 *     latest generation are replayed on the first of its maps
 *   - Champion: a loaded genome (or the scenario's champion) on a map of your
 *     choice, compared with the best of the ongoing evolution, each one on
 *     its own or all in the same mine
 *   - Play: you steer the dwarf with the keyboard; the brain panel shows
 *     what the champion would do in the same situation
 */

import packageJson from '../package.json';
import { MlpBrain, mlpBrainFromGenome, type Brain, type Decision } from './agent/brain.ts';
import { demoInput, ImitationTrainer, imitationSupported, parseDemoFile, toDemoFile, type Demo } from './learn/imitation.ts';
import { toNeatFile } from './neat/file.ts';
import { NeatBrain } from './neat/network.ts';
import type { NeatGenerationStats } from './neat/population.ts';
import { readSensors } from './agent/sensors.ts';
import { ACTIONS, SCENARIOS, scenarioConfig, type Action, type ScenarioId, type SimConfig } from './config.ts';
import { computeFitness } from './evo/fitness.ts';
import type { GenerationStats } from './evo/population.ts';
import { encode } from './nn/network.ts';
import { loadBrain } from './sim/brainFile.ts';
import { DEFAULT_CHAMPIONS, genomeName } from './sim/catalog.ts';
import { episodeStats, Match } from './sim/evaluate.ts';
import { toGenomeFile, type GenomeMeta } from './sim/genomeFile.ts';
import type { Algorithm, TopGenome, WorkerRequest, WorkerResponse } from './sim/protocol.ts';
import { entryBrain, entryDwarf, entryLast, Replay, type ReplayEntry } from './sim/replay.ts';
import { BrainView, type BrainSnapshot, type EdgeMode } from './ui/brainView.ts';
import { FitnessChart } from './ui/charts.ts';
import { MineView, type DwarfMarker } from './ui/mineView.ts';
import { generateMap } from './world/mapgen.ts';
import { createWorld, isOver, stepWorld, type DeathCause, type Dwarf, type World } from './world/world.ts';

type Mode = 'evolve' | 'champion' | 'manual';

const SPEEDS = [1, 2, 5, 10, 20, 50, 100, 250]; // ticks per second
const TOP_COUNT = 10;
const ARENA_COLORS = ['#3fb6e8', '#e8743b', '#9be86a', '#d36be8', '#f4c430'];

// ---------------------------------------------------------------------------
// DOM
// ---------------------------------------------------------------------------

function $<T extends HTMLElement>(id: string): T {
  const el = document.getElementById(id);
  if (!el) {
    throw new Error(`Missing element #${id}`);
  }
  return el as T;
}

const ui = {
  version: $('version'),
  scenario: $<HTMLSelectElement>('scenario'),
  algorithm: $<HTMLSelectElement>('algorithm'),
  record: $<HTMLButtonElement>('record'),
  demoCount: $('demo-count'),
  trainStudent: $<HTMLButtonElement>('train-student'),
  saveDemos: $<HTMLButtonElement>('save-demos'),
  loadDemos: $<HTMLInputElement>('load-demos'),
  mineTitle: $('mine-title'),
  mineSub: $('mine-sub'),
  play: $<HTMLButtonElement>('play'),
  step: $<HTMLButtonElement>('step'),
  speed: $<HTMLInputElement>('speed'),
  speedLabel: $('speed-label'),
  save: $<HTMLButtonElement>('save'),
  runSeed: $<HTMLInputElement>('run-seed'),
  reset: $<HTMLButtonElement>('reset'),
  auto: $<HTMLInputElement>('auto'),
  nextGen: $<HTMLButtonElement>('next-gen'),
  turboN: $<HTMLSelectElement>('turbo-n'),
  turbo: $<HTMLButtonElement>('turbo'),
  stop: $<HTMLButtonElement>('stop'),
  mapSeed: $<HTMLInputElement>('map-seed'),
  newMap: $<HTMLButtonElement>('new-map'),
  bundled: $<HTMLSelectElement>('bundled'),
  arena: $<HTMLInputElement>('arena'),
  loadFile: $<HTMLInputElement>('load-file'),
  manualSeed: $<HTMLInputElement>('manual-seed'),
  manualNew: $<HTMLButtonElement>('manual-new'),
  stats: $('dwarf-stats'),
  roster: $('roster'),
  message: $('message'),
  brainSub: $('brain-sub'),
  brainInfo: $('brain-info'),
  chartSub: $('chart-sub'),
  summary: $('gen-summary'),
};

const mineView = new MineView($<HTMLCanvasElement>('mine'), 40, 30);
const brainView = new BrainView($<HTMLCanvasElement>('brain'), (text) => {
  ui.brainInfo.textContent = text || ' ';
});
const chart = new FitnessChart($<HTMLCanvasElement>('chart'));

// ---------------------------------------------------------------------------
// Champions
// ---------------------------------------------------------------------------

interface Champion {
  readonly name: string;
  /** Original JSON: every match builds its own brain (memory is per-dwarf). */
  readonly file: unknown;
  readonly config: SimConfig;
  readonly meta: GenomeMeta;
}

function championFrom(name: string, data: unknown): Champion {
  const loaded = loadBrain(data);
  return { name, file: data, config: loaded.config, meta: loaded.meta };
}

function championBrain(champion: Champion): Brain {
  return loadBrain(champion.file).brain;
}

/**
 * Every genome in `genomes/` is bundled into the page (Vite imports them at
 * build time). The displayed name comes from the catalog or the file name.
 */
const BUNDLED_FILES = import.meta.glob<unknown>('../genomes/*.json', { eager: true, import: 'default' });

const fileId = (path: string): string => path.replace(/^.*\//, '').replace(/\.json$/, '');

const BUNDLED_ENTRIES = Object.entries(BUNDLED_FILES)
  .map(([path, data]) => ({ id: fileId(path), champion: championFrom(genomeName(path), data) }))
  .sort((a, b) => (a.champion.name < b.champion.name ? -1 : 1));

const BUNDLED: Champion[] = BUNDLED_ENTRIES.map((e) => e.champion);

/** The default champions are looked up by file id, not by (translatable) display name. */
const bundledById = (id: string): Champion => {
  const entry = BUNDLED_ENTRIES.find((e) => e.id === id);
  if (!entry) {
    throw new Error(`Missing bundled genome genomes/${id}.json`);
  }
  return entry.champion;
};

const BUILT_IN: Record<ScenarioId, Champion> = {
  classic: bundledById(DEFAULT_CHAMPIONS.classic),
  deep: bundledById(DEFAULT_CHAMPIONS.deep),
};

function fillBundled(): void {
  const options = BUNDLED.filter((c) => c.config.scenario === state.scenario);
  ui.bundled.innerHTML = options.map((c) => `<option value="${BUNDLED.indexOf(c)}">${escapeHtml(c.name)}</option>`).join('');
  const current = BUNDLED.indexOf(state.champion);
  if (current >= 0 && options.includes(state.champion)) {
    ui.bundled.value = String(current);
  }
}

// ---------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------

const state = {
  scenario: 'classic' as ScenarioId,
  algorithm: 'mlp' as Algorithm,
  mode: 'evolve' as Mode,
  playing: true,
  speedIndex: 3,
  dirty: true,
  // evolution
  runSeed: 1,
  awaitingReady: true,
  workerBusy: false,
  history: [] as GenerationStats[],
  lastStats: null as GenerationStats | null,
  lastTop: [] as readonly TopGenome[],
  evolveReplay: null as Replay | null,
  evolveSelected: 0,
  // champion
  champion: BUILT_IN.classic,
  championReplay: null as Replay | null,
  championSelected: 0,
  // manual play
  manualWorld: null as World | null,
  /** The "shadow" champion that thinks alongside the player, and its latest idea. */
  shadow: null as Brain | null,
  shadowDecision: null as Decision | null,
  // imitation learning
  recording: false,
  demos: [] as Demo[],
  previousAction: null as number | null,
  training: false,
};

const config = (): SimConfig => scenarioConfig(state.scenario);

// ---------------------------------------------------------------------------
// Worker
// ---------------------------------------------------------------------------

const worker = new Worker(new URL('./sim/worker.ts', import.meta.url), { type: 'module' });
const send = (message: WorkerRequest): void => worker.postMessage(message);

worker.onmessage = (event: MessageEvent<WorkerResponse>) => {
  const message = event.data;
  switch (message.type) {
    case 'ready':
      state.awaitingReady = false;
      state.workerBusy = false;
      requestGenerations(1);
      break;
    case 'generation':
      if (state.awaitingReady) {
        return;
      }
      state.history.push(message.stats);
      state.lastStats = message.stats;
      renderChart();
      break;
    case 'done':
      if (state.awaitingReady) {
        return;
      }
      state.workerBusy = false;
      state.lastTop = message.top;
      state.lastStats = message.stats;
      state.evolveReplay = buildEvolveReplay(message.stats, message.top);
      state.evolveSelected = 0;
      if (ui.auto.checked) {
        state.playing = true;
      }
      setMessage(message.stopped ? `Turbo stopped at generation ${message.stats.generation}.` : '');
      updateControls();
      renderChart();
      state.dirty = true;
      break;
    case 'error':
      state.workerBusy = false;
      setMessage(`Worker error: ${message.message}`, true);
      updateControls();
      break;
  }
};

function startRun(seed: number): void {
  state.runSeed = seed;
  state.awaitingReady = true;
  state.history = [];
  state.lastStats = null;
  state.lastTop = [];
  state.evolveReplay = null;
  state.workerBusy = true;
  send({ type: 'init', runSeed: seed, scenario: state.scenario, algorithm: state.algorithm });
  renderChart();
  updateControls();
  state.dirty = true;
}

function requestGenerations(count: number): void {
  if (state.workerBusy || state.awaitingReady) {
    return;
  }
  state.workerBusy = true;
  send({ type: 'run', generations: count, topCount: TOP_COUNT });
  updateControls();
}

// ---------------------------------------------------------------------------
// Replays
// ---------------------------------------------------------------------------

function brainFromTop(top: TopGenome, cfg: SimConfig): Brain {
  return top.kind === 'neat' ? new NeatBrain(top.neat, cfg) : mlpBrainFromGenome(top.genome, cfg);
}

function buildEvolveReplay(stats: GenerationStats, top: readonly TopGenome[]): Replay {
  const cfg = config();
  const map = generateMap(stats.mapSeeds[0] ?? 0, cfg.world, cfg.map);
  const entries: ReplayEntry[] = top.map((t, i) => ({
    label: `#${i + 1}`,
    match: new Match(map, [brainFromTop(t, cfg)], cfg),
    slot: 0,
    evaluatedFitness: t.fitness,
  }));
  return new Replay(map, entries);
}

function buildChampionReplay(): Replay {
  const cfg = state.champion.config;
  const map = generateMap(readSeed(ui.mapSeed), cfg.world, cfg.map);
  const contestants: Array<{ label: string; brain: Brain; sensors: SimConfig['sensors']; fitness?: number }> = [
    { label: state.champion.name, brain: championBrain(state.champion), sensors: cfg.sensors },
  ];
  // the best of the ongoing evolution, if it is in the same scenario
  if (state.lastStats && cfg.scenario === state.scenario) {
    state.lastTop.slice(0, 3).forEach((t, i) => {
      // evolved genomes use the scenario's sensors, not the champion's
      const evoConfig = config();
      contestants.push({ label: `Gen ${state.lastStats!.generation} #${i + 1}`, brain: brainFromTop(t, evoConfig), sensors: evoConfig.sensors, fitness: t.fitness });
    });
  }
  let entries: ReplayEntry[];
  if (ui.arena.checked) {
    const match = new Match(map, contestants.map((c) => c.brain), cfg, contestants.map((c) => c.sensors));
    entries = contestants.map((c, slot) => ({ label: c.label, match, slot, ...(c.fitness === undefined ? {} : { evaluatedFitness: c.fitness }) }));
  } else {
    entries = contestants.map((c) => ({
      label: c.label,
      match: new Match(map, [c.brain], cfg, [c.sensors]),
      slot: 0,
      ...(c.fitness === undefined ? {} : { evaluatedFitness: c.fitness }),
    }));
  }
  return new Replay(map, entries);
}

function currentReplay(): Replay | null {
  if (state.mode === 'evolve') {
    return state.evolveReplay;
  }
  if (state.mode === 'champion') {
    return state.championReplay;
  }
  return null;
}

function selectedIndex(): number {
  return state.mode === 'evolve' ? state.evolveSelected : state.championSelected;
}

function select(index: number): void {
  if (state.mode === 'evolve') {
    state.evolveSelected = index;
  } else {
    state.championSelected = index;
  }
  state.dirty = true;
}

function selectedEntry(): ReplayEntry | null {
  const replay = currentReplay();
  return replay?.entries[selectedIndex()] ?? null;
}

function restartChampion(): void {
  state.championReplay = buildChampionReplay();
  state.championSelected = 0;
  state.playing = true;
  updateControls();
  state.dirty = true;
}

// ---------------------------------------------------------------------------
// Manual play
// ---------------------------------------------------------------------------

function startManual(): void {
  const cfg = config();
  state.manualWorld = createWorld(generateMap(readSeed(ui.manualSeed), cfg.world, cfg.map), 1, cfg.world);
  state.previousAction = null;
  state.shadow = championBrain(BUILT_IN[state.scenario]);
  state.shadow.reset();
  thinkShadow();
  state.dirty = true;
}

/** The "shadow" champion looks at the player's situation and decides what it would do (once per tick). */
function thinkShadow(): void {
  const world = state.manualWorld;
  const dwarf = world?.dwarves[0];
  state.shadowDecision = world && dwarf?.alive && state.shadow ? state.shadow.think(readSensors(world, dwarf, config().sensors)) : null;
}

const KEY_ACTIONS: Record<string, Action> = {
  ArrowUp: 'UP',
  ArrowDown: 'DOWN',
  ArrowLeft: 'LEFT',
  ArrowRight: 'RIGHT',
  w: 'UP',
  s: 'DOWN',
  a: 'LEFT',
  d: 'RIGHT',
  ' ': 'IDLE',
};

window.addEventListener('keydown', (event) => {
  if (state.mode !== 'manual' || event.target instanceof HTMLInputElement || event.target instanceof HTMLSelectElement) {
    return;
  }
  if (event.key === 'r' || event.key === 'R') {
    startManual();
    return;
  }
  const action = KEY_ACTIONS[event.key.length === 1 ? event.key.toLowerCase() : event.key];
  if (!action || !state.manualWorld) {
    return;
  }
  event.preventDefault();
  if (!isOver(state.manualWorld)) {
    const index = ACTIONS.indexOf(action);
    const dwarf = state.manualWorld.dwarves[0]!;
    if (state.recording && dwarf.alive) {
      // the input the network would see now, and the move you chose
      const input = demoInput(readSensors(state.manualWorld, dwarf, config().sensors), state.previousAction, config().sensors.MEMORY);
      state.demos.push({ input: Array.from(input), action: index });
      updateDemoControls();
    }
    stepWorld(state.manualWorld, [action]);
    state.previousAction = index;
    thinkShadow();
    state.dirty = true;
  }
});

// ---------------------------------------------------------------------------
// Rendering
// ---------------------------------------------------------------------------

function render(): void {
  renderMine();
  renderStats();
  renderRoster();
  renderBrain();
}

function collapsesOf(world: World): Array<{ x: number; y: number; ticksLeft: number }> {
  return world.pendingCollapses.map((c) => ({ x: c.x, y: c.y, ticksLeft: c.at - world.tick + 1 }));
}

function renderMine(): void {
  if (state.mode === 'manual') {
    const world = state.manualWorld;
    if (!world) {
      return;
    }
    const dwarf = world.dwarves[0]!;
    mineView.render(world.grid, [{ x: dwarf.x, y: dwarf.y, alive: dwarf.alive, selected: true, ghost: false }], {
      visited: dwarf.visited,
      senseFrom: dwarf,
      senseRadius: config().sensors.GOLD_SENSE_RADIUS,
      senseView: config().sensors.VIEW,
      rayLength: config().sensors.RAY_LENGTH,
      collapses: collapsesOf(world),
      collapseRadius: world.config.COLLAPSE_RADIUS,
    });
    ui.mineTitle.textContent = `Play · ${SCENARIOS[state.scenario].name}`;
    ui.mineSub.textContent = `map seed ${world.mapSeed} · tick ${world.tick}`;
    return;
  }

  const replay = currentReplay();
  const entry = selectedEntry();
  if (!replay || !entry) {
    ui.mineTitle.textContent = state.mode === 'evolve' ? 'Evolve' : 'Champion';
    ui.mineSub.textContent = 'waiting for the first generation…';
    return;
  }
  const selected = entryDwarf(entry);
  const markers: DwarfMarker[] = replay.entries.map((e, i) => {
    const d = entryDwarf(e);
    const sameWorld = e.match === entry.match;
    return {
      x: d.x,
      y: d.y,
      alive: d.alive,
      selected: e === entry,
      ghost: !sameWorld,
      ...(replay.shared ? { color: ARENA_COLORS[i % ARENA_COLORS.length]! } : {}),
    };
  });
  const world = entry.match.world;
  mineView.render(world.grid, markers, {
    visited: selected.visited,
    ...(selected.alive
      ? {
          senseFrom: selected,
          senseRadius: entry.match.sensors[entry.slot]!.GOLD_SENSE_RADIUS,
          senseView: entry.match.sensors[entry.slot]!.VIEW,
          rayLength: entry.match.sensors[entry.slot]!.RAY_LENGTH,
        }
      : {}),
    collapses: collapsesOf(world),
    collapseRadius: world.config.COLLAPSE_RADIUS,
  });
  const where = `${SCENARIOS[entry.match.config.scenario].name} · map seed ${replay.map.seed} · tick ${replay.tick}`;
  if (state.mode === 'evolve') {
    ui.mineTitle.textContent = `Generation ${state.lastStats?.generation ?? 0}`;
    ui.mineSub.textContent = `the ${replay.entries.length} best · ${where}`;
  } else {
    ui.mineTitle.textContent = replay.shared ? 'Arena' : 'Champion';
    ui.mineSub.textContent = where;
  }
}

function statTile(label: string, value: string, bar?: number): string {
  const barHtml = bar === undefined ? '' : `<div class="bar"><span style="width:${Math.round(Math.max(0, Math.min(1, bar)) * 100)}%"></span></div>`;
  return `<div class="stat"><span class="k">${label}</span><span class="v">${value}</span>${barHtml}</div>`;
}

const DEATH_TEXT: Record<DeathCause, string> = { energy: 'exhausted', drowned: 'drowned', collapse: 'buried' };

let lastStatsHtml = '';
function renderStats(): void {
  let dwarf: Dwarf | null = null;
  let tick = 0;
  let cfg = config();
  if (state.mode === 'manual') {
    dwarf = state.manualWorld?.dwarves[0] ?? null;
    tick = state.manualWorld?.tick ?? 0;
  } else {
    const entry = selectedEntry();
    if (entry) {
      dwarf = entryDwarf(entry);
      tick = entry.match.world.tick;
      cfg = entry.match.config;
    }
  }
  let html = '';
  if (dwarf) {
    const fitness = computeFitness(episodeStats(dwarf), cfg.fitness);
    html = [
      statTile('Energy', dwarf.alive ? dwarf.energy.toFixed(1) : DEATH_TEXT[dwarf.deathCause ?? 'energy'], dwarf.energy / cfg.world.START_ENERGY),
      statTile('Gold', String(dwarf.gold)),
      statTile('Explored', String(dwarf.uniqueVisited)),
      statTile('Mushrooms', String(dwarf.mushroomsEaten)),
      statTile('Idle ticks', String(dwarf.idleTicks)),
      statTile('Fitness', fitness.toFixed(1)),
      statTile('Tick', `${tick}/${cfg.world.MAX_TICKS}`),
    ].join('');
  }
  if (html !== lastStatsHtml) {
    ui.stats.innerHTML = html;
    lastStatsHtml = html;
  }
}

let lastRosterHtml = '';
function renderRoster(): void {
  const replay = currentReplay();
  let html = '';
  if (replay && state.mode !== 'manual') {
    html = replay.entries
      .map((entry, i) => {
        const d = entryDwarf(entry);
        const pressed = i === selectedIndex();
        const dot = replay.shared ? `<span style="color:${ARENA_COLORS[i % ARENA_COLORS.length]}">●</span> ` : '';
        const fit = entry.evaluatedFitness === undefined ? '' : ` <span class="muted">${entry.evaluatedFitness.toFixed(1)}</span>`;
        const cause = d.alive ? '' : ` <span class="muted">${DEATH_TEXT[d.deathCause ?? 'energy']}</span>`;
        return `<li><button data-index="${i}" aria-pressed="${pressed}"><span class="${d.alive ? '' : 'dead'}">${dot}${escapeHtml(entry.label)}${fit}</span><span>${cause} <span class="gold">◆${d.gold}</span></span></button></li>`;
      })
      .join('');
  }
  if (html !== lastRosterHtml) {
    ui.roster.innerHTML = html;
    lastRosterHtml = html;
  }
}

function snapshotOf(brain: Brain, decision: Decision | null): BrainSnapshot | null {
  if (decision) {
    return { labels: brain.inputLabels, outputLabels: ACTIONS, trace: decision.trace, chosen: decision.actionIndex };
  }
  if (brain instanceof MlpBrain) {
    return { labels: brain.inputLabels, outputLabels: ACTIONS, trace: { kind: 'idle', network: brain.network }, chosen: null };
  }
  if (brain instanceof NeatBrain) {
    return { labels: brain.inputLabels, outputLabels: ACTIONS, trace: brain.idleTrace(), chosen: null };
  }
  return null;
}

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

function renderBrain(): void {
  let snapshot: BrainSnapshot | null = null;
  let subtitle = '';
  if (state.mode === 'manual') {
    if (state.shadow) {
      snapshot = snapshotOf(state.shadow, state.shadowDecision);
      const champion = BUILT_IN[state.scenario];
      subtitle = state.shadowDecision ? `${champion.name}, in your place, would choose ${state.shadowDecision.action}` : `${champion.name} is watching`;
    }
  } else {
    const entry = selectedEntry();
    if (entry) {
      const brain = entryBrain(entry);
      const last = entryLast(entry);
      snapshot = snapshotOf(brain, last?.decision ?? null);
      subtitle = last
        ? `${entry.label} · tick ${last.tick}: ${last.decision.action} → ${OUTCOME_TEXT[last.outcome] ?? last.outcome}`
        : `${entry.label} · waiting for the first tick`;
    }
  }
  ui.brainSub.textContent = subtitle;
  brainView.render(snapshot);
}

function renderChart(): void {
  chart.render(state.history);
  const s = state.lastStats;
  ui.chartSub.textContent = `${SCENARIOS[state.scenario].name} · ${state.algorithm === 'neat' ? 'NEAT' : 'layered network'} · run seed ${state.runSeed}`;
  if (!s) {
    ui.summary.innerHTML = '';
    return;
  }
  const item = (k: string, v: string): string => `<div><dt>${k}</dt><dd>${v}</dd></div>`;
  ui.summary.innerHTML = [
    item('Generation', String(s.generation)),
    item('Max', s.max.toFixed(1)),
    item('Mean', s.mean.toFixed(1)),
    item('Median', s.median.toFixed(1)),
    item('Gold (best)', s.bestGold.toFixed(2)),
    item('Gold (mean)', s.meanGold.toFixed(2)),
    ...('species' in s
      ? [
          item('Species', String((s as NeatGenerationStats).species)),
          item('Hidden neurons', String((s as NeatGenerationStats).bestHidden)),
          item('Connections', String((s as NeatGenerationStats).bestConnections)),
        ]
      : []),
  ].join('');
}

// ---------------------------------------------------------------------------
// Controls
// ---------------------------------------------------------------------------

function setMode(mode: Mode): void {
  state.mode = mode;
  for (const tab of document.querySelectorAll<HTMLButtonElement>('.tab')) {
    tab.setAttribute('aria-selected', String(tab.dataset.mode === mode));
  }
  for (const el of document.querySelectorAll<HTMLElement>('[data-show]')) {
    el.hidden = !(el.dataset.show ?? '').split(' ').includes(mode);
  }
  if (mode === 'champion' && !state.championReplay) {
    restartChampion();
  }
  if (mode === 'manual' && !state.manualWorld) {
    startManual();
  }
  setMessage('');
  updateControls();
  state.dirty = true;
}

function setScenario(scenario: ScenarioId): void {
  state.scenario = scenario;
  ui.scenario.value = scenario;
  if (state.champion.config.scenario !== scenario) {
    state.champion = BUILT_IN[scenario];
  }
  state.championReplay = null;
  state.manualWorld = null;
  fillBundled();
  state.demos = [];
  state.recording = false;
  updateDemoControls();
  startRun(readSeed(ui.runSeed));
  setMode(state.mode);
}

function updateControls(): void {
  ui.play.textContent = state.playing ? '❚❚ Pause' : '▶ Play';
  ui.speedLabel.textContent = `${SPEEDS[state.speedIndex]} tick/s`;
  const busy = state.workerBusy || state.awaitingReady;
  ui.nextGen.disabled = busy;
  ui.turbo.disabled = busy;
  ui.stop.disabled = !state.workerBusy || state.awaitingReady;
  ui.turbo.textContent = busy && !state.awaitingReady ? 'Turbo…' : 'Turbo';
  ui.save.disabled = !selectedEntry();
}

function setMessage(text: string, error = false): void {
  ui.message.textContent = text;
  ui.message.classList.toggle('error', error);
}

function readSeed(input: HTMLInputElement): number {
  const value = Math.floor(Number(input.value));
  const seed = Number.isFinite(value) ? Math.min(0xffffffff, Math.max(0, value)) : 0;
  input.value = String(seed);
  return seed;
}

function escapeHtml(text: string): string {
  return text.replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
}

function downloadJson(filename: string, data: unknown): void {
  const blob = new Blob([`${JSON.stringify(data)}\n`], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

for (const tab of document.querySelectorAll<HTMLButtonElement>('.tab')) {
  tab.addEventListener('click', () => setMode(tab.dataset.mode as Mode));
}

ui.scenario.addEventListener('change', () => setScenario(ui.scenario.value as ScenarioId));
ui.algorithm.addEventListener('change', () => {
  state.algorithm = ui.algorithm.value as Algorithm;
  startRun(readSeed(ui.runSeed));
});

// --- imitation learning: record your moves and train an apprentice ---

function updateDemoControls(): void {
  ui.record.setAttribute('aria-pressed', String(state.recording));
  ui.record.textContent = state.recording ? '■ Stop' : '● Record';
  ui.demoCount.textContent = `${state.demos.length} moves`;
  ui.trainStudent.disabled = state.training || state.demos.length === 0;
  ui.saveDemos.disabled = state.demos.length === 0;
}

ui.record.addEventListener('click', () => {
  if (!imitationSupported(config())) {
    setMessage('Imitation does not support "hidden" memory.', true);
    return;
  }
  state.recording = !state.recording;
  updateDemoControls();
  ui.record.blur(); // the arrow keys must move the dwarf, not the focus
});

ui.trainStudent.addEventListener('click', () => {
  if (state.demos.length < 50) {
    setMessage(`Only ${state.demos.length} moves: a decent apprentice needs at least a few hundred. Training anyway.`);
  }
  const cfg = config();
  const trainer = new ImitationTrainer(state.demos, cfg, { epochs: 80, seed: state.demos.length });
  state.training = true;
  state.recording = false;
  updateDemoControls();
  const tick = (): void => {
    const report = trainer.train(4);
    if (report) {
      setMessage(`Apprentice: epoch ${report.epoch}/80 · loss ${report.loss.toFixed(3)} · imitates your moves ${(report.accuracy * 100).toFixed(0)}% of the time`);
    }
    if (!trainer.done) {
      setTimeout(tick, 0);
      return;
    }
    state.training = false;
    updateDemoControls();
    const meta: GenomeMeta = { savedAt: new Date().toISOString(), note: `imitation learning from ${state.demos.length} moves` };
    const file = toGenomeFile(encode(trainer.network), trainer.network.shape, meta, cfg.scenario, cfg.sensors.MEMORY, cfg.sensors.VIEW);
    state.champion = championFrom('Apprentice (your moves)', file);
    setMode('champion');
    restartChampion();
    setMessage(`Apprentice trained on ${state.demos.length} moves (accuracy ${((trainer.history.at(-1)?.accuracy ?? 0) * 100).toFixed(0)}%). Here it is at work.`);
  };
  tick();
});

ui.saveDemos.addEventListener('click', () => downloadJson(`deep-delve-games-${state.scenario}.json`, toDemoFile(state.demos, config())));

ui.loadDemos.addEventListener('change', async () => {
  const file = ui.loadDemos.files?.[0];
  ui.loadDemos.value = '';
  if (!file) {
    return;
  }
  try {
    const demos = parseDemoFile(JSON.parse(await file.text()), config());
    state.demos.push(...demos);
    updateDemoControls();
    setMessage(`Added ${demos.length} moves from ${file.name}.`);
  } catch (error) {
    setMessage(`Could not load ${file.name}: ${error instanceof Error ? error.message : String(error)}`, true);
  }
});

ui.play.addEventListener('click', () => {
  const replay = currentReplay();
  if (replay?.done && state.mode === 'champion') {
    restartChampion();
    return;
  }
  state.playing = !state.playing;
  updateControls();
});

ui.step.addEventListener('click', () => {
  state.playing = false;
  currentReplay()?.step();
  updateControls();
  state.dirty = true;
});

ui.speed.addEventListener('input', () => {
  state.speedIndex = Number(ui.speed.value);
  updateControls();
});

ui.save.addEventListener('click', () => {
  const entry = selectedEntry();
  const brain = entry ? entryBrain(entry) : null;
  if (!entry || !(brain instanceof MlpBrain || brain instanceof NeatBrain)) {
    setMessage('This brain cannot be saved from here.', true);
    return;
  }
  const cfg = entry.match.config;
  const generation = state.mode === 'evolve' ? state.lastStats?.generation : undefined;
  const meta: GenomeMeta = {
    savedAt: new Date().toISOString(),
    note: entry.label,
    ...(state.mode === 'evolve' ? { runSeed: state.runSeed } : {}),
    ...(generation === undefined ? {} : { generation }),
    ...(entry.evaluatedFitness === undefined ? {} : { fitness: entry.evaluatedFitness }),
  };
  const name = state.mode === 'evolve' ? `deep-delve-${cfg.scenario}-${brain.kind}-seed${state.runSeed}-gen${generation}-${entry.label.replace('#', 'n')}` : `deep-delve-${cfg.scenario}-${brain.kind}`;
  downloadJson(
    `${name}.json`,
    brain instanceof NeatBrain
      ? toNeatFile(brain.genome, cfg, meta)
      : toGenomeFile(encode(brain.network), brain.network.shape, meta, cfg.scenario, cfg.sensors.MEMORY, cfg.sensors.VIEW),
  );
});

ui.reset.addEventListener('click', () => startRun(readSeed(ui.runSeed)));
ui.nextGen.addEventListener('click', () => requestGenerations(1));
ui.turbo.addEventListener('click', () => {
  requestGenerations(Number(ui.turboN.value));
  setMessage(`Turbo: ${ui.turboN.value} generations in the Worker…`);
});
ui.stop.addEventListener('click', () => send({ type: 'stop' }));

ui.newMap.addEventListener('click', () => {
  ui.mapSeed.value = String(readSeed(ui.mapSeed) + 1);
  restartChampion();
});
ui.mapSeed.addEventListener('change', restartChampion);
ui.arena.addEventListener('change', restartChampion);

ui.bundled.addEventListener('change', () => {
  state.champion = BUNDLED[Number(ui.bundled.value)] ?? BUILT_IN[state.scenario];
  restartChampion();
  setMessage(`Loaded ${state.champion.name}.`);
});

ui.loadFile.addEventListener('change', async () => {
  const file = ui.loadFile.files?.[0];
  ui.loadFile.value = '';
  if (!file) {
    return;
  }
  try {
    const champion = championFrom(file.name.replace(/\.json$/i, ''), JSON.parse(await file.text()));
    state.champion = champion;
    if (champion.config.scenario !== state.scenario) {
      setScenario(champion.config.scenario);
      state.champion = champion;
    }
    setMode('champion');
    restartChampion();
    setMessage(`Loaded ${file.name} (${SCENARIOS[champion.config.scenario].name}).`);
  } catch (error) {
    setMessage(`Could not load ${file.name}: ${error instanceof Error ? error.message : String(error)}`, true);
  }
});

ui.manualSeed.addEventListener('change', startManual);
ui.manualNew.addEventListener('click', () => {
  ui.manualSeed.value = String(readSeed(ui.manualSeed) + 1);
  startManual();
});

for (const button of document.querySelectorAll<HTMLButtonElement>('[data-edges]')) {
  button.addEventListener('click', () => {
    brainView.mode = button.dataset.edges as EdgeMode;
    for (const other of document.querySelectorAll<HTMLButtonElement>('[data-edges]')) {
      other.setAttribute('aria-pressed', String(other === button));
    }
    state.dirty = true;
  });
}

ui.roster.addEventListener('click', (event) => {
  const button = (event.target as HTMLElement).closest<HTMLButtonElement>('button[data-index]');
  if (button) {
    select(Number(button.dataset.index));
  }
});

$<HTMLCanvasElement>('mine').addEventListener('click', (event) => {
  const replay = currentReplay();
  if (!replay) {
    return;
  }
  const cell = mineView.cellAt(event);
  const here = replay.entries
    .map((entry, index) => ({ entry, index }))
    .filter(({ entry }) => entryDwarf(entry).x === cell.x && entryDwarf(entry).y === cell.y);
  if (here.length > 0) {
    // several dwarves on the same cell: each click cycles through them
    const current = here.findIndex(({ index }) => index === selectedIndex());
    select(here[(current + 1) % here.length]!.index);
  }
});

window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => {
  state.dirty = true;
  renderChart();
});

// ---------------------------------------------------------------------------
// Animation loop
// ---------------------------------------------------------------------------

let accumulator = 0;
let lastTime = performance.now();

function frame(now: number): void {
  const dt = Math.min(0.25, (now - lastTime) / 1000);
  lastTime = now;
  const replay = currentReplay();

  if (state.playing && replay) {
    if (!replay.done) {
      accumulator += dt * (SPEEDS[state.speedIndex] ?? 20);
      const ticks = Math.min(500, Math.floor(accumulator));
      accumulator -= ticks;
      for (let i = 0; i < ticks && !replay.done; i += 1) {
        replay.step();
      }
      if (ticks > 0) {
        state.dirty = true;
      }
    } else {
      accumulator = 0;
      if (state.mode === 'evolve' && ui.auto.checked) {
        requestGenerations(1);
      } else {
        state.playing = false;
        updateControls();
      }
    }
  }

  if (state.dirty) {
    state.dirty = false;
    render();
    updateControls();
  }
  requestAnimationFrame(frame);
}

ui.version.textContent = `v${packageJson.version}`;
ui.speed.value = String(state.speedIndex);
ui.scenario.value = state.scenario;
ui.algorithm.value = state.algorithm;
fillBundled();
updateDemoControls();
setMode('evolve');
renderChart();
startRun(readSeed(ui.runSeed));
requestAnimationFrame(frame);
