/**
 * Punto d'ingresso del browser: collega simulazione, Worker e pannelli.
 *
 * Tre modalità:
 *   - Evoluzione: il Worker evolve la popolazione; qui si rigiocano i 10
 *     migliori dell'ultima generazione sulla prima delle sue mappe
 *   - Campione: un genoma caricato (o il campione alpha) su una mappa a
 *     scelta, confrontato con il migliore dell'evoluzione in corso
 *   - Gioca: il nano si guida da tastiera; il pannello del cervello mostra
 *     cosa farebbe il campione nella stessa situazione
 */

import alphaChampionFile from '../genomes/alpha-champion.json';
import packageJson from '../package.json';
import { decide } from './agent/dwarf.ts';
import { INPUT_LABELS, readSensors } from './agent/sensors.ts';
import { ACTIONS, BRAIN_SHAPE, DEFAULT_SIM_CONFIG, SENSORS, WORLD, type Action } from './config.ts';
import { computeFitness } from './evo/fitness.ts';
import type { GenerationStats } from './evo/population.ts';
import { decode, encode, type Network } from './nn/network.ts';
import { Episode, episodeStats } from './sim/evaluate.ts';
import { parseGenomeFile, sameShape, toGenomeFile, type GenomeMeta } from './sim/genomeFile.ts';
import type { TopGenome, WorkerRequest, WorkerResponse } from './sim/protocol.ts';
import { Replay, type ReplayEntry } from './sim/replay.ts';
import { BrainView, type BrainSnapshot, type EdgeMode } from './ui/brainView.ts';
import { FitnessChart } from './ui/charts.ts';
import { MineView, type DwarfMarker } from './ui/mineView.ts';
import { generateMap } from './world/mapgen.ts';
import { createWorld, isOver, stepWorld, type Dwarf, type World } from './world/world.ts';

type Mode = 'evolve' | 'champion' | 'manual';

const SPEEDS = [1, 2, 5, 10, 20, 50, 100, 250]; // tick al secondo
const TOP_COUNT = 10;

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
  loadAlpha: $<HTMLButtonElement>('load-alpha'),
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

const mineView = new MineView($<HTMLCanvasElement>('mine'), WORLD.WIDTH, WORLD.HEIGHT);
const brainView = new BrainView($<HTMLCanvasElement>('brain'), INPUT_LABELS, ACTIONS, (text) => {
  ui.brainInfo.textContent = text || ' ';
});
const chart = new FitnessChart($<HTMLCanvasElement>('chart'));

// ---------------------------------------------------------------------------
// Stato
// ---------------------------------------------------------------------------

interface Champion {
  readonly name: string;
  readonly genome: Float64Array;
  readonly network: Network;
  readonly meta: GenomeMeta;
}

function championFrom(name: string, data: unknown): Champion {
  const loaded = parseGenomeFile(data);
  if (!sameShape(loaded.shape, BRAIN_SHAPE)) {
    throw new Error(`La rete del file è [${loaded.shape.sizes.join(', ')}], quella dei nani è [${BRAIN_SHAPE.sizes.join(', ')}]`);
  }
  return { name, genome: loaded.genome, network: decode(loaded.genome, loaded.shape), meta: loaded.meta };
}

const ALPHA_CHAMPION = championFrom('Campione alpha', alphaChampionFile);

const state = {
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
  champion: ALPHA_CHAMPION,
  championReplay: null as Replay | null,
  championSelected: 0,
  // gioco manuale
  manualWorld: null as World | null,
};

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
  send({ type: 'init', runSeed: seed });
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

function buildEvolveReplay(stats: GenerationStats, top: readonly TopGenome[]): Replay {
  const map = generateMap(stats.mapSeeds[0] ?? 0);
  const entries: ReplayEntry[] = top.map((t, i) => ({
    label: `#${i + 1}`,
    episode: Episode.fromGenome(t.genome, map),
    evaluatedFitness: t.fitness,
  }));
  return new Replay(map, entries);
}

function buildChampionReplay(): Replay {
  const map = generateMap(readSeed(ui.mapSeed));
  const entries: ReplayEntry[] = [
    { label: state.champion.name, episode: new Episode(state.champion.network, map) },
  ];
  const best = state.lastTop[0];
  if (best && state.lastStats) {
    entries.push({
      label: `Migliore gen ${state.lastStats.generation}`,
      episode: Episode.fromGenome(best.genome, map),
      evaluatedFitness: best.fitness,
    });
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

// ---------------------------------------------------------------------------
// Gioco manuale
// ---------------------------------------------------------------------------

function startManual(): void {
  state.manualWorld = createWorld(generateMap(readSeed(ui.manualSeed)));
  state.dirty = true;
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
    stepWorld(state.manualWorld, [action]);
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

function renderMine(): void {
  if (state.mode === 'manual') {
    const world = state.manualWorld;
    if (!world) {
      return;
    }
    const dwarf = world.dwarves[0]!;
    mineView.render(world.grid, [{ x: dwarf.x, y: dwarf.y, alive: dwarf.alive, selected: true }], {
      visited: dwarf.visited,
      senseFrom: dwarf,
      senseRadius: SENSORS.GOLD_SENSE_RADIUS,
    });
    ui.mineTitle.textContent = 'Gioca';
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
  const selected = entry.episode.dwarf;
  const markers: DwarfMarker[] = replay.entries.map((e) => ({
    x: e.episode.dwarf.x,
    y: e.episode.dwarf.y,
    alive: e.episode.dwarf.alive,
    selected: e === entry,
  }));
  mineView.render(entry.episode.world.grid, markers, {
    visited: selected.visited,
    ...(selected.alive ? { senseFrom: selected, senseRadius: SENSORS.GOLD_SENSE_RADIUS } : {}),
  });
  if (state.mode === 'evolve') {
    ui.mineTitle.textContent = `Generazione ${state.lastStats?.generation ?? 0}`;
    ui.mineSub.textContent = `i ${replay.entries.length} migliori · mappa seed ${replay.map.seed} · tick ${replay.tick}`;
  } else {
    ui.mineTitle.textContent = 'Campione';
    ui.mineSub.textContent = `mappa seed ${replay.map.seed} · tick ${replay.tick}`;
  }
}

function statTile(label: string, value: string, bar?: number): string {
  const barHtml = bar === undefined ? '' : `<div class="bar"><span style="width:${Math.round(Math.max(0, Math.min(1, bar)) * 100)}%"></span></div>`;
  return `<div class="stat"><span class="k">${label}</span><span class="v">${value}</span>${barHtml}</div>`;
}

let lastStatsHtml = '';
function renderStats(): void {
  let dwarf: Dwarf | null = null;
  let tick = 0;
  if (state.mode === 'manual') {
    dwarf = state.manualWorld?.dwarves[0] ?? null;
    tick = state.manualWorld?.tick ?? 0;
  } else {
    const entry = selectedEntry();
    dwarf = entry?.episode.dwarf ?? null;
    tick = entry?.episode.world.tick ?? 0;
  }
  let html = '';
  if (dwarf) {
    const fitness = computeFitness(episodeStats(dwarf), DEFAULT_SIM_CONFIG.fitness);
    html = [
      statTile('Energia', dwarf.alive ? dwarf.energy.toFixed(1) : 'morto', dwarf.energy / WORLD.START_ENERGY),
      statTile('Oro', String(dwarf.gold)),
      statTile('Esplorate', String(dwarf.uniqueVisited)),
      statTile('Tick fermo', String(dwarf.idleTicks)),
      statTile('Fitness', fitness.toFixed(1)),
      statTile('Tick', `${tick}/${WORLD.MAX_TICKS}`),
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
        const d = entry.episode.dwarf;
        const pressed = i === selectedIndex();
        const fit = entry.evaluatedFitness === undefined ? '' : ` <span class="muted">${entry.evaluatedFitness.toFixed(1)}</span>`;
        return `<li><button data-index="${i}" aria-pressed="${pressed}"><span class="${d.alive ? '' : 'dead'}">${escapeHtml(entry.label)}${fit}</span><span class="gold">◆${d.gold}</span></button></li>`;
      })
      .join('');
  }
  if (html !== lastRosterHtml) {
    ui.roster.innerHTML = html;
    lastRosterHtml = html;
  }
}

function renderBrain(): void {
  let snapshot: BrainSnapshot | null = null;
  let subtitle = '';
  if (state.mode === 'manual') {
    const world = state.manualWorld;
    if (world) {
      const dwarf = world.dwarves[0]!;
      const decision = decide(state.champion.network, readSensors(world, dwarf));
      snapshot = { network: state.champion.network, forward: decision.forward, chosen: decision.actionIndex };
      subtitle = `${state.champion.name}, al tuo posto, sceglierebbe ${decision.action}`;
    }
  } else {
    const entry = selectedEntry();
    if (entry) {
      const { episode } = entry;
      const last = episode.last;
      if (last) {
        snapshot = { network: episode.brain, forward: last.decision.forward, chosen: last.decision.actionIndex };
        subtitle = `${entry.label} · tick ${last.tick}: ${last.decision.action} → ${OUTCOME_TEXT[last.outcome]}`;
      } else {
        const preview = decide(episode.brain, readSensors(episode.world, episode.dwarf));
        snapshot = { network: episode.brain, forward: preview.forward, chosen: preview.actionIndex };
        subtitle = `${entry.label} · prima mossa: ${preview.action}`;
      }
    }
  }
  ui.brainSub.textContent = subtitle;
  brainView.render(snapshot);
}

const OUTCOME_TEXT: Record<string, string> = {
  move: 'si sposta',
  eat: 'mangia un fungo',
  dig: 'scava',
  'dig-gold': 'scava oro!',
  bump: 'sbatte contro il bedrock',
  idle: 'resta fermo',
  dead: 'morto',
};

function renderChart(): void {
  chart.render(state.history);
  const s = state.lastStats;
  ui.chartSub.textContent = `seed run ${state.runSeed}`;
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
    state.championReplay = buildChampionReplay();
    state.championSelected = 0;
    state.playing = true;
  }
  if (mode === 'manual' && !state.manualWorld) {
    startManual();
  }
  setMessage('');
  updateControls();
  state.dirty = true;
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

ui.play.addEventListener('click', () => {
  const replay = currentReplay();
  if (replay?.done && state.mode === 'champion') {
    state.championReplay = buildChampionReplay();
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
  if (!entry) {
    return;
  }
  const generation = state.mode === 'evolve' ? state.lastStats?.generation : undefined;
  const meta: GenomeMeta = {
    savedAt: new Date().toISOString(),
    note: entry.label,
    ...(state.mode === 'evolve' ? { runSeed: state.runSeed } : {}),
    ...(generation === undefined ? {} : { generation }),
    ...(entry.evaluatedFitness === undefined ? {} : { fitness: entry.evaluatedFitness }),
  };
  const name = state.mode === 'evolve' ? `deep-delve-seed${state.runSeed}-gen${generation}-${entry.label.replace('#', 'n')}` : 'deep-delve-campione';
  downloadJson(`${name}.json`, toGenomeFile(encode(entry.episode.brain), BRAIN_SHAPE, meta));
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
  state.championReplay = buildChampionReplay();
  state.playing = true;
  updateControls();
  state.dirty = true;
});
ui.mapSeed.addEventListener('change', () => {
  state.championReplay = buildChampionReplay();
  state.dirty = true;
});

ui.loadAlpha.addEventListener('click', () => {
  state.champion = ALPHA_CHAMPION;
  state.championReplay = buildChampionReplay();
  state.championSelected = 0;
  setMessage('Caricato il campione alpha.');
  state.dirty = true;
});

ui.loadFile.addEventListener('change', async () => {
  const file = ui.loadFile.files?.[0];
  ui.loadFile.value = '';
  if (!file) {
    return;
  }
  try {
    state.champion = championFrom(file.name.replace(/\.json$/i, ''), JSON.parse(await file.text()));
    state.championReplay = buildChampionReplay();
    state.championSelected = 0;
    state.playing = true;
    setMode('champion');
    setMessage(`Caricato ${file.name}.`);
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
    .filter(({ entry }) => entry.episode.dwarf.x === cell.x && entry.episode.dwarf.y === cell.y);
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
setMode('evolve');
renderChart();
startRun(readSeed(ui.runSeed));
requestAnimationFrame(frame);
