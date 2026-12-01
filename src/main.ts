/**
 * Punto d'ingresso del browser: collega simulazione, Worker e pannelli.
 *
 * Tre modalità, in ognuno dei due scenari (classico e profondo):
 *   - Evoluzione: il Worker evolve la popolazione; qui si rigiocano i 10
 *     migliori dell'ultima generazione sulla prima delle sue mappe
 *   - Campione: un genoma caricato (o il campione dello scenario) su una mappa
 *     a scelta, confrontato con i migliori dell'evoluzione in corso, ognuno
 *     da solo o tutti nella stessa miniera
 *   - Gioca: il nano si guida da tastiera; il pannello del cervello mostra
 *     cosa farebbe il campione nella stessa situazione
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

const SPEEDS = [1, 2, 5, 10, 20, 50, 100, 250]; // tick al secondo
const TOP_COUNT = 10;
const ARENA_COLORS = ['#3fb6e8', '#e8743b', '#9be86a', '#d36be8', '#f4c430'];

// ---------------------------------------------------------------------------
// DOM
// ---------------------------------------------------------------------------

function $<T extends HTMLElement>(id: string): T {
  const el = document.getElementById(id);
  if (!el) {
    throw new Error(`Elemento #${id} mancante`);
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
// Campioni
// ---------------------------------------------------------------------------

interface Champion {
  readonly name: string;
  /** JSON originale: ogni partita crea il suo cervello (la memoria è per-nano). */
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
 * Tutti i genomi in `genomes/` sono inclusi nella pagina (Vite li importa al
 * build). Il nome mostrato viene dalla nota del file o dal nome del file.
 */
const BUNDLED_FILES = import.meta.glob<unknown>('../genomes/*.json', { eager: true, import: 'default' });

const BUNDLED_NAMES: Record<string, string> = {
  'alpha-champion': 'Campione alpha (rete a strati)',
  'deep-champion': 'Campione profondo (rete a strati)',
  'classic-rays': 'Rete a strati, vista a raggi',
  'classic-neat': 'NEAT',
  'classic-student': 'Allievo del campione alpha (imitation)',
  'deep-neat': 'NEAT',
  'deep-student': 'Allievo del campione profondo (imitation)',
};

const BUNDLED: Champion[] = Object.entries(BUNDLED_FILES)
  .map(([path, data]) => {
    const id = path.replace(/^.*\//, '').replace(/\.json$/, '');
    return championFrom(BUNDLED_NAMES[id] ?? id, data);
  })
  .sort((a, b) => (a.name < b.name ? -1 : 1));

const BUILT_IN: Record<ScenarioId, Champion> = {
  classic: BUNDLED.find((c) => c.name.startsWith('Campione alpha'))!,
  deep: BUNDLED.find((c) => c.name.startsWith('Campione profondo'))!,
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
// Stato
// ---------------------------------------------------------------------------

const state = {
  scenario: 'classic' as ScenarioId,
  algorithm: 'mlp' as Algorithm,
  mode: 'evolve' as Mode,
  playing: true,
  speedIndex: 4,
  dirty: true,
  // evoluzione
  runSeed: 1,
  awaitingReady: true,
  workerBusy: false,
  history: [] as GenerationStats[],
  lastStats: null as GenerationStats | null,
  lastTop: [] as readonly TopGenome[],
  evolveReplay: null as Replay | null,
  evolveSelected: 0,
  // campione
  champion: BUILT_IN.classic,
  championReplay: null as Replay | null,
  championSelected: 0,
  // gioco manuale
  manualWorld: null as World | null,
  /** Il campione "ombra" che pensa insieme al giocatore, e la sua ultima idea. */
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
      setMessage(message.stopped ? `Turbo interrotto alla generazione ${message.stats.generation}.` : '');
      updateControls();
      renderChart();
      state.dirty = true;
      break;
    case 'error':
      state.workerBusy = false;
      setMessage(`Errore nel Worker: ${message.message}`, true);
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
// Repliche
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
  // i migliori dell'evoluzione in corso, se è dello stesso scenario
  if (state.lastStats && cfg.scenario === state.scenario) {
    state.lastTop.slice(0, 3).forEach((t, i) => {
      // i genomi dell'evoluzione usano i sensori dello scenario, non quelli del campione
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
// Gioco manuale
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

/** Il campione "ombra" guarda la situazione del giocatore e decide cosa farebbe (una volta per tick). */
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
      // l'input che la rete vedrebbe adesso, e la mossa che hai scelto tu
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
    ui.mineTitle.textContent = `Gioca · ${SCENARIOS[state.scenario].name}`;
    ui.mineSub.textContent = `mappa seed ${world.mapSeed} · tick ${world.tick}`;
    return;
  }

  const replay = currentReplay();
  const entry = selectedEntry();
  if (!replay || !entry) {
    ui.mineTitle.textContent = state.mode === 'evolve' ? 'Evoluzione' : 'Campione';
    ui.mineSub.textContent = 'in attesa della prima generazione…';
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
  const where = `${SCENARIOS[entry.match.config.scenario].name} · mappa seed ${replay.map.seed} · tick ${replay.tick}`;
  if (state.mode === 'evolve') {
    ui.mineTitle.textContent = `Generazione ${state.lastStats?.generation ?? 0}`;
    ui.mineSub.textContent = `i ${replay.entries.length} migliori · ${where}`;
  } else {
    ui.mineTitle.textContent = replay.shared ? 'Arena' : 'Campione';
    ui.mineSub.textContent = where;
  }
}

function statTile(label: string, value: string, bar?: number): string {
  const barHtml = bar === undefined ? '' : `<div class="bar"><span style="width:${Math.round(Math.max(0, Math.min(1, bar)) * 100)}%"></span></div>`;
  return `<div class="stat"><span class="k">${label}</span><span class="v">${value}</span>${barHtml}</div>`;
}

const DEATH_TEXT: Record<DeathCause, string> = { energia: 'sfinito', annegato: 'annegato', crollo: 'sepolto' };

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
      statTile('Energia', dwarf.alive ? dwarf.energy.toFixed(1) : DEATH_TEXT[dwarf.deathCause ?? 'energia'], dwarf.energy / cfg.world.START_ENERGY),
      statTile('Oro', String(dwarf.gold)),
      statTile('Esplorate', String(dwarf.uniqueVisited)),
      statTile('Funghi', String(dwarf.mushroomsEaten)),
      statTile('Tick fermo', String(dwarf.idleTicks)),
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
        const cause = d.alive ? '' : ` <span class="muted">${DEATH_TEXT[d.deathCause ?? 'energia']}</span>`;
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
  move: 'si sposta',
  eat: 'mangia un fungo',
  swim: 'nuota',
  dig: 'scava',
  'dig-gold': 'scava oro!',
  'dig-unstable': 'scava roccia instabile: crollerà!',
  bump: 'sbatte contro il bedrock',
  idle: 'resta fermo',
  dead: 'morto',
};

function renderBrain(): void {
  let snapshot: BrainSnapshot | null = null;
  let subtitle = '';
  if (state.mode === 'manual') {
    if (state.shadow) {
      snapshot = snapshotOf(state.shadow, state.shadowDecision);
      const champion = BUILT_IN[state.scenario];
      subtitle = state.shadowDecision ? `${champion.name}, al tuo posto, sceglierebbe ${state.shadowDecision.action}` : `${champion.name} osserva`;
    }
  } else {
    const entry = selectedEntry();
    if (entry) {
      const brain = entryBrain(entry);
      const last = entryLast(entry);
      snapshot = snapshotOf(brain, last?.decision ?? null);
      subtitle = last
        ? `${entry.label} · tick ${last.tick}: ${last.decision.action} → ${OUTCOME_TEXT[last.outcome] ?? last.outcome}`
        : `${entry.label} · in attesa del primo tick`;
    }
  }
  ui.brainSub.textContent = subtitle;
  brainView.render(snapshot);
}

function renderChart(): void {
  chart.render(state.history);
  const s = state.lastStats;
  ui.chartSub.textContent = `${SCENARIOS[state.scenario].name} · ${state.algorithm === 'neat' ? 'NEAT' : 'rete a strati'} · seed run ${state.runSeed}`;
  if (!s) {
    ui.summary.innerHTML = '';
    return;
  }
  const item = (k: string, v: string): string => `<div><dt>${k}</dt><dd>${v}</dd></div>`;
  ui.summary.innerHTML = [
    item('Generazione', String(s.generation)),
    item('Max', s.max.toFixed(1)),
    item('Media', s.mean.toFixed(1)),
    item('Mediana', s.median.toFixed(1)),
    item('Oro (migliore)', s.bestGold.toFixed(2)),
    item('Oro (media)', s.meanGold.toFixed(2)),
    ...('species' in s
      ? [
          item('Specie', String((s as NeatGenerationStats).species)),
          item('Neuroni nascosti', String((s as NeatGenerationStats).bestHidden)),
          item('Connessioni', String((s as NeatGenerationStats).bestConnections)),
        ]
      : []),
  ].join('');
}

// ---------------------------------------------------------------------------
// Controlli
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
  ui.play.textContent = state.playing ? '❚❚ Pausa' : '▶ Play';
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

// --- imitation learning: registra le tue mosse e addestra un allievo ---

function updateDemoControls(): void {
  ui.record.setAttribute('aria-pressed', String(state.recording));
  ui.record.textContent = state.recording ? '■ Stop' : '● Registra';
  ui.demoCount.textContent = `${state.demos.length} mosse`;
  ui.trainStudent.disabled = state.training || state.demos.length === 0;
  ui.saveDemos.disabled = state.demos.length === 0;
}

ui.record.addEventListener('click', () => {
  if (!imitationSupported(config())) {
    setMessage('L\'imitazione non supporta la memoria "hidden".', true);
    return;
  }
  state.recording = !state.recording;
  updateDemoControls();
  ui.record.blur(); // le frecce devono muovere il nano, non il focus
});

ui.trainStudent.addEventListener('click', () => {
  if (state.demos.length < 50) {
    setMessage(`Solo ${state.demos.length} mosse: per un allievo decente ne servono almeno qualche centinaio. Addestro comunque.`);
  }
  const cfg = config();
  const trainer = new ImitationTrainer(state.demos, cfg, { epochs: 80, seed: state.demos.length });
  state.training = true;
  state.recording = false;
  updateDemoControls();
  const tick = (): void => {
    const report = trainer.train(4);
    if (report) {
      setMessage(`Allievo: epoca ${report.epoch}/80 · loss ${report.loss.toFixed(3)} · imita le tue mosse nel ${(report.accuracy * 100).toFixed(0)}% dei casi`);
    }
    if (!trainer.done) {
      setTimeout(tick, 0);
      return;
    }
    state.training = false;
    updateDemoControls();
    const meta: GenomeMeta = { savedAt: new Date().toISOString(), note: `imitation learning da ${state.demos.length} mosse` };
    const file = toGenomeFile(encode(trainer.network), trainer.network.shape, meta, cfg.scenario, cfg.sensors.MEMORY, cfg.sensors.VIEW);
    state.champion = championFrom('Allievo (tue mosse)', file);
    setMode('champion');
    restartChampion();
    setMessage(`Allievo addestrato su ${state.demos.length} mosse (accuratezza ${((trainer.history.at(-1)?.accuracy ?? 0) * 100).toFixed(0)}%). Eccolo all'opera.`);
  };
  tick();
});

ui.saveDemos.addEventListener('click', () => downloadJson(`deep-delve-partite-${state.scenario}.json`, toDemoFile(state.demos, config())));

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
    setMessage(`Aggiunte ${demos.length} mosse da ${file.name}.`);
  } catch (error) {
    setMessage(`Impossibile caricare ${file.name}: ${error instanceof Error ? error.message : String(error)}`, true);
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
    setMessage('Questo cervello non si può salvare da qui.', true);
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
  setMessage(`Turbo: ${ui.turboN.value} generazioni nel Worker…`);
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
  setMessage(`Caricato ${state.champion.name}.`);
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
    setMessage(`Caricato ${file.name} (${SCENARIOS[champion.config.scenario].name}).`);
  } catch (error) {
    setMessage(`Impossibile caricare ${file.name}: ${error instanceof Error ? error.message : String(error)}`, true);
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
    // più nani nella stessa cella: un clic dopo l'altro li scorre
    const current = here.findIndex(({ index }) => index === selectedIndex());
    select(here[(current + 1) % here.length]!.index);
  }
});

window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => {
  state.dirty = true;
  renderChart();
});

// ---------------------------------------------------------------------------
// Ciclo di animazione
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
