import { describe, expect, it } from 'vitest';
import { BAND_LEVELS, bandOf, MAX_MEALS, MECHANIC_FROM, energyField, generateLevel, guaranteedPath, levelParams, CYCLE_STEP, ENTRANCE_EXTRA, MAX_CYCLE_STRENGTH, MECHANIC_RAMP, TEACHING_LEVELS, THEMES, TIGHTEN_UNTIL } from '../src/delve/levels.ts';
import { WORLD, type Action } from '../src/config.ts';
import { createGrid, getTile, setTile } from '../src/world/grid.ts';
import { Tile } from '../src/world/tiles.ts';
import { createWorld, isOver, stepWorld } from '../src/world/world.ts';
import type { Level } from '../src/delve/levels.ts';
import { addHiddenLayer, addHiddenNeurons, delveShape, geneScales, LAYER_SCALE, layerScalesAfterNewLayer, unitScales } from '../src/delve/grow.ts';
import { mutateInPlace } from '../src/evo/operators.ts';
import { DELVE_INPUTS, DELVE_LABELS, ladderSensed, NO_SENSES, readDelveSensors, SENSE_INPUTS, senseRadius } from '../src/delve/senses.ts';
import { argmax } from '../src/nn/math.ts';
import { createNetwork, decode, encode, forward } from '../src/nn/network.ts';
import { Rng } from '../src/rng.ts';
import { existsSync, mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { Clan, CLAN_RULES, EXAM_ATTEMPTS, examNeeded, MAX_REQUIRED_RATE, requiredRate, genomeFromBase64, genomeToBase64, levelCost, memberName, type HistoryPoint } from '../src/delve/clan.ts';
import { clanView, createDelveHost, type HostResponse } from '../src/delve/host.ts';
import { loadClan, saveClan } from '../src/delve/save.ts';
import { outcomeOf, playGame, type BatchOutcomes, type Evaluator } from '../src/delve/evaluate.ts';
import { DelveApp, stageLayout } from '../src/tui/delveApp.ts';
import { Screen } from '../src/tui/screen.ts';
import { drawMine } from '../src/tui/mine.ts';

/** A "perfect" dwarf: it follows the guaranteed path, digging where needed. */
function perfectRun(level: Level, ignoreCollapses: boolean): { escaped: boolean; energy: number } {
  const world = createWorld(level.map, 1, ignoreCollapses ? { ...level.params.world, COLLAPSE_DELAY: 10_000 } : level.params.world);
  const dwarf = world.dwarves[0]!;
  for (const cell of guaranteedPath(level)) {
    const dx = cell.x - dwarf.x;
    const dy = cell.y - dwarf.y;
    const action: Action = dx === 1 ? 'RIGHT' : dx === -1 ? 'LEFT' : dy === 1 ? 'DOWN' : 'UP';
    // a cell to dig takes two ticks: dig, then step
    for (let tries = 0; tries < 2 && (dwarf.x !== cell.x || dwarf.y !== cell.y) && !isOver(world); tries += 1) {
      stepWorld(world, [action]);
    }
    if (isOver(world)) break;
  }
  return { escaped: dwarf.escaped, energy: dwarf.energy };
}


/** Makes the frontier's last EXAM_WINDOW exams perfect, so the clan is skilled enough to descend. */
function passExams(clan: Clan, rate = 1): void {
  const level = clan.frontier;
  (clan as unknown as { recentExams: Array<{ level: number; rate: number }> }).recentExams = Array.from({ length: CLAN_RULES.EXAM_WINDOW }, () => ({ level, rate }));
}

describe('infinite mine: levels', () => {
  it('parameters get harder going down', () => {
    const p1 = levelParams(1);
    const p10 = levelParams(10);
    const p20 = levelParams(20);
    expect(p10.ladderDistance).toBeGreaterThan(p1.ladderDistance);
    expect(p10.map.ROCK_FRACTION).toBeGreaterThan(p1.map.ROCK_FRACTION);
    expect(p10.map.MUSHROOM_DENSITY).toBeLessThan(p1.map.MUSHROOM_DENSITY);
    expect(p10.energyBudget).toBeGreaterThan(p1.energyBudget);
    expect(p1.mechanics).toEqual([]);
    expect(levelParams(4).mechanics).toEqual(['hunger']);
    expect(levelParams(7).mechanics).toEqual(['hunger', 'water']);
    expect(p10.mechanics).toEqual(['hunger', 'water', 'collapses']);
    expect(p20.mechanics).toEqual(['hunger', 'water', 'collapses', 'dark', 'gas']);
    expect(levelParams(13).senseRadius).toBeLessThan(p1.senseRadius);
    expect(() => levelParams(0)).toThrow();
  });

  it('the tightening stops at TIGHTEN_UNTIL and each mechanic stops growing MECHANIC_RAMP levels after it appears', () => {
    const at = levelParams(TIGHTEN_UNTIL);
    for (let level = TIGHTEN_UNTIL + 1; level <= TEACHING_LEVELS; level += 1) {
      const p = levelParams(level);
      expect(p.ladderDistance).toBe(at.ladderDistance);
      expect(p.energyBudget).toBe(at.energyBudget);
      expect(p.map.ROCK_FRACTION).toBe(at.map.ROCK_FRACTION);
      expect(p.map.MUSHROOM_DENSITY).toBe(at.map.MUSHROOM_DENSITY);
    }
    expect(levelParams(TIGHTEN_UNTIL - 1).energyBudget).toBeLessThan(at.energyBudget);
    // the last mechanic, gas, appears at 16 and stops growing at the last teaching level
    expect(TEACHING_LEVELS).toBe(16 + MECHANIC_RAMP);
    expect(levelParams(TEACHING_LEVELS - 1).gasFraction).toBeLessThan(levelParams(TEACHING_LEVELS).gasFraction);
  });

  it('past the teaching levels come bands of BAND_LEVELS levels, their themes in turn, stronger each cycle up to a cap', () => {
    expect(bandOf(TEACHING_LEVELS)).toBeNull();
    // the band's first level is its entrance: the theme is strongest there, and that is the wall
    const first = bandOf(TEACHING_LEVELS + 1)!;
    expect(first).toMatchObject({ index: 0, theme: 'flooded', cycle: 0, from: TEACHING_LEVELS + 1, entrance: true, strength: 1 + ENTRANCE_EXTRA.flooded });
    expect(bandOf(TEACHING_LEVELS + 2)).toMatchObject({ index: 0, entrance: false, strength: 1 });
    expect(bandOf(TEACHING_LEVELS + BAND_LEVELS)!.index).toBe(0);
    expect(bandOf(TEACHING_LEVELS + BAND_LEVELS + 1)).toMatchObject({ index: 1, theme: 'collapsing', entrance: true });
    const cycleLength = THEMES.length * BAND_LEVELS;
    expect(bandOf(TEACHING_LEVELS + cycleLength + 2)).toMatchObject({ theme: 'flooded', cycle: 1, strength: 1.25 });
    expect(bandOf(TEACHING_LEVELS + 10 * cycleLength + 2)!.strength).toBe(MAX_CYCLE_STRENGTH);
    // after the entrance every level of the band is alike
    const a = levelParams(TEACHING_LEVELS + 2);
    const b = levelParams(TEACHING_LEVELS + BAND_LEVELS);
    expect({ ...b, level: 0 }).toEqual({ ...a, level: 0 });
    expect({ ...levelParams(TEACHING_LEVELS + 1), level: 0, band: null }).not.toEqual({ ...a, level: 0, band: null });
  });

  it('each theme strengthens its own side of the mine', () => {
    const settled = levelParams(TEACHING_LEVELS);
    const full = (theme: (typeof THEMES)[number]): ReturnType<typeof levelParams> =>
      levelParams(TEACHING_LEVELS + THEMES.indexOf(theme) * BAND_LEVELS + 2);
    expect(full('flooded').map.WATER_FRACTION).toBeGreaterThan(settled.map.WATER_FRACTION);
    expect(full('flooded').fords[1]).toBeLessThan(settled.fords[0]);
    expect(full('collapsing').map.UNSTABLE_FRACTION).toBeGreaterThan(settled.map.UNSTABLE_FRACTION);
    // the Blind Depths cap the senses even for a clan that bought every sense
    expect(settled.senseCap).toBe(Infinity);
    const everything = { ...NO_SENSES, lantern: true, radiusBonus: 6 };
    expect(senseRadius(full('dark'), everything)).toBeLessThan(senseRadius(settled, everything));
    expect(senseRadius(full('dark'), everything)).toBe(full('dark').senseCap + 1);
    expect(full('gassy').gasFraction).toBeGreaterThan(settled.gasFraction);
    expect(full('gassy').world.GAS_COST).toBeGreaterThan(settled.world.GAS_COST);
    // and the gas is in the dirt too, so it can't be dug around
    expect(settled.gasInDirt).toBe(0);
    expect(full('gassy').gasInDirt).toBeGreaterThan(0);
    expect(full('narrow').energyBudget).toBeGreaterThan(settled.energyBudget);
    expect(full('narrow').ladderDistance).toBeGreaterThan(settled.ladderDistance);
    // and leaves the rest as it was
    expect(full('flooded').senseCap).toBe(settled.senseCap);
    expect(full('dark').map).toEqual(settled.map);
  });

  it('the requirement stops at MAX_REQUIRED_RATE and the cost grows like the income', () => {
    expect(requiredRate(1)).toBe(0.3);
    expect(requiredRate(7)).toBeCloseTo(MAX_REQUIRED_RATE, 10);
    expect(requiredRate(1000)).toBe(MAX_REQUIRED_RATE);
    // cost / depth bonus is the same at every level
    const ratio = (n: number): number => levelCost(n) / (1 + CLAN_RULES.DEPTH_BONUS * (n - 1));
    for (const n of [10, 100, 1000]) expect(ratio(n)).toBeCloseTo(ratio(1), 0);
  });

  it('same arguments, same variant; different variants, different maps', () => {
    const a = generateLevel(7, 3, 'train', 0);
    const b = generateLevel(7, 3, 'train', 0);
    const c = generateLevel(7, 3, 'train', 1);
    const exam = generateLevel(7, 3, 'exam', 0);
    expect(a.map.grid.cells).toEqual(b.map.grid.cells);
    expect(a.ladder).toEqual(b.ladder);
    expect(c.map.grid.cells).not.toEqual(a.map.grid.cells);
    expect(exam.map.grid.cells).not.toEqual(a.map.grid.cells);
  });

  it('the ladder is below the start and reachable within the budget, or out of reach without eating (hunger)', () => {
    for (const n of [1, 5, 9, 12, 16, 25]) {
      for (let v = 0; v < 4; v += 1) {
        const level = generateLevel(1, n, 'train', v);
        expect(getTile(level.map.grid, level.ladder.x, level.ladder.y)).toBe(Tile.LADDER);
        expect(level.ladder.y).toBeGreaterThan(level.map.start.y);
        const fromStart = energyField(level.map.grid, level.map.start, level.params.world);
        const cost = fromStart[level.ladder.y * level.map.grid.width + level.ladder.x]!;
        const { START_ENERGY } = level.params.world;
        if (level.meals.length === 0) expect(cost).toBeLessThanOrEqual(START_ENERGY * level.params.energyBudget);
        else expect(cost).toBeGreaterThanOrEqual(START_ENERGY * level.params.hunger);
      }
    }
  });

  it('hunger: from level 4 the dwarves set out hungrier and many ladders can only be reached by eating on the way', () => {
    for (let n = 1; n < MECHANIC_FROM.hunger; n += 1) {
      expect(levelParams(n).farShare).toBe(0);
      expect(levelParams(n).world.START_ENERGY).toBe(WORLD.START_ENERGY);
      expect(generateLevel(1, n, 'train', 0).meals).toEqual([]);
    }
    expect(levelParams(MECHANIC_FROM.hunger).world.START_ENERGY).toBeLessThan(WORLD.START_ENERGY);
    expect(levelParams(TEACHING_LEVELS).world.START_ENERGY).toBeLessThan(levelParams(MECHANIC_FROM.hunger).world.START_ENERGY);
    // far and near ladders both come up: the distance changes a lot from one variant to the next
    const levels = Array.from({ length: 16 }, (_, v) => generateLevel(2, 12, 'train', v));
    const far = levels.filter((l) => l.meals.length > 0);
    expect(far.length).toBeGreaterThan(0);
    expect(far.length).toBeLessThan(levels.length);
    for (const level of far) {
      expect(level.meals.length).toBeLessThanOrEqual(MAX_MEALS);
      for (const m of level.meals) expect(getTile(level.map.grid, m.x, m.y)).toBe(Tile.MUSHROOM);
      // the perfect dwarf eats on the way and gets there
      const result = perfectRun(level, true);
      expect(result.escaped).toBe(true);
    }
    const distance = (l: Level): number => Math.hypot(l.ladder.x - l.map.start.x, l.ladder.y - l.map.start.y);
    expect(Math.max(...levels.map(distance)) - Math.min(...levels.map(distance))).toBeGreaterThan(10);
  }, 30_000);

  it('every band theme, at its strongest, still has a solvable variant a perfect dwarf walks to the ladder', () => {
    // the entrance of each theme in the first cycle at the cap
    const capCycle = Math.ceil((MAX_CYCLE_STRENGTH - 1) / CYCLE_STEP);
    const strongest = TEACHING_LEVELS + capCycle * THEMES.length * BAND_LEVELS + 1;
    for (let t = 0; t < THEMES.length; t += 1) {
      const n = strongest + t * BAND_LEVELS;
      expect(bandOf(n)!.strength).toBe(MAX_CYCLE_STRENGTH + ENTRANCE_EXTRA[THEMES[t]!]);
      for (const kind of ['train', 'exam'] as const) {
        const level = generateLevel(3, n, kind, 0);
        const result = perfectRun(level, true);
        expect(result.escaped, `level ${n} (${THEMES[t]}) ${kind}`).toBe(true);
        expect(result.energy).toBeGreaterThan(0);
      }
    }
  });

  it('a perfect dwarf reaches the ladder in every variant of levels 1–30', () => {
    let runs = 0;
    for (let n = 1; n <= 30; n += 1) {
      for (const kind of ['train', 'exam'] as const) {
        for (let v = 0; v < 2; v += 1) {
          const level = generateLevel(3, n, kind, v);
          const result = perfectRun(level, true);
          expect(result.escaped, `level ${n} ${kind} ${v}`).toBe(true);
          expect(result.energy).toBeGreaterThan(0);
          runs += 1;
        }
      }
    }
    expect(runs).toBe(120);
  });

  it('on screen an unfound ladder looks like the ground that was there', () => {
    const grid = createGrid(2, 1, Tile.DIRT);
    setTile(grid, 1, 0, Tile.LADDER);
    const hidden = new Screen(4, 1, 'truecolor');
    drawMine(hidden, 0, 0, grid, [], { disguise: { x: 1, y: 0, as: Tile.ROCK } }, 2);
    expect(hidden.render().replace(/\x1b\[[0-9;?]*[a-zA-Z]/g, '')).not.toContain('▼');
    const shown = new Screen(4, 1, 'truecolor');
    drawMine(shown, 0, 0, grid, [], {}, 2);
    expect(shown.render().replace(/\x1b\[[0-9;?]*[a-zA-Z]/g, '')).toContain('▼');
  });

  it('from level 16 there is gas', () => {
    expect(generateLevel(1, 15, 'train', 0).map.grid.cells.includes(Tile.GAS)).toBe(false);
    expect(generateLevel(1, 18, 'train', 0).map.grid.cells.includes(Tile.GAS)).toBe(true);
  });

  it('gas drains energy, the ladder lets the dwarf out', () => {
    const grid = createGrid(4, 1, Tile.EMPTY);
    setTile(grid, 1, 0, Tile.GAS);
    setTile(grid, 2, 0, Tile.LADDER);
    const world = createWorld({ seed: 0, grid, start: { x: 0, y: 0 } }, 1, WORLD);
    const dwarf = world.dwarves[0]!;
    expect(stepWorld(world, ['RIGHT'])).toEqual(['gas']);
    expect(dwarf.energy).toBe(WORLD.START_ENERGY - WORLD.TICK_COST - WORLD.GAS_COST);
    expect(stepWorld(world, ['RIGHT'])).toEqual(['exit']);
    expect(dwarf.escaped).toBe(true);
    expect(dwarf.alive).toBe(true);
    expect(dwarf.escapeTick).toBe(1);
    expect(isOver(world)).toBe(true);
    expect(stepWorld(world, ['LEFT'])).toEqual(['exit']); // once off the map it no longer acts
    expect(dwarf.x).toBe(2);
  });
});

describe('infinite mine: one brain', () => {
  it('the inputs are always the same; unbought senses are zero', () => {
    expect(DELVE_INPUTS).toBe(DELVE_LABELS.length);
    expect(DELVE_INPUTS).toBe(96);
    const level = generateLevel(1, 18, 'train', 0);
    const world = createWorld(level.map, 1, level.params.world);
    const dwarf = world.dwarves[0]!;
    stepWorld(world, ['DOWN']);
    const radius = senseRadius(level.params, NO_SENSES);
    const off = readDelveSensors(world, dwarf, level.ladder, radius, NO_SENSES);
    const on = readDelveSensors(world, dwarf, level.ladder, radius, { ...NO_SENSES, echo: true, memory: true, waterSmell: true, canary: true });
    for (const group of Object.values(SENSE_INPUTS)) {
      for (const i of group) expect(off[i]).toBe(0);
    }
    expect(SENSE_INPUTS.memory.some((i) => on[i] === 1)).toBe(true); // it just did DOWN
    // it just left the cell above: "visited N"
    expect(off[DELVE_LABELS.indexOf('visited N')]).toBe(1);
    // the ladder is sensed only from nearby
    const sensed = off[DELVE_LABELS.indexOf('ladder sensed')];
    expect(sensed).toBe(ladderSensed(dwarf, level.ladder, radius) ? 1 : 0);
  });

  it('in the dark the senses shrink; lantern and radius lengthen them', () => {
    const dark = levelParams(16);
    expect(senseRadius(levelParams(1), NO_SENSES)).toBe(8);
    expect(senseRadius(dark, NO_SENSES)).toBe(5);
    expect(senseRadius(dark, { ...NO_SENSES, lantern: true })).toBe(7);
    expect(senseRadius(dark, { ...NO_SENSES, radiusBonus: 2 })).toBe(7);
  });

  it('new neurons do not change the network\'s answers', () => {
    const rng = new Rng(5);
    const shape = delveShape([12]);
    const genome = encode(createNetwork(shape, rng));
    const grown = addHiddenNeurons(genome, shape, 4, rng);
    expect(grown.shape.sizes).toEqual([96, 16, 5]);
    for (let k = 0; k < 20; k += 1) {
      const input = Array.from({ length: DELVE_INPUTS }, () => rng.range(-1, 1));
      const a = forward(decode(genome, shape), input).output;
      const b = forward(decode(grown.genome, grown.shape), input).output;
      Array.from(a).forEach((v, i) => expect(b[i]).toBeCloseTo(v, 12));
    }
  });

  it('after a new layer each layer mutates on its own scale (biases of the output layer stay at 1)', () => {
    const shape = delveShape([12]);
    const scales = layerScalesAfterNewLayer(unitScales(shape));
    expect(scales).toEqual([{ w: 1, b: 1 }, { w: LAYER_SCALE, b: LAYER_SCALE }, { w: 1 / LAYER_SCALE, b: 1 }]);
    const grownShape = delveShape([12, 12]);
    const genes = geneScales(grownShape, scales);
    const first = DELVE_INPUTS * 12 + 12;
    expect(genes.length).toBe(first + 12 * 12 + 12 + 12 * 5 + 5);
    expect(genes[first - 1]).toBe(1); // last bias of the first layer
    expect(genes[first]).toBe(LAYER_SCALE); // first weight of the new layer
    expect(genes[first + 144 + 11]).toBe(LAYER_SCALE); // its last bias
    expect(genes[first + 156]).toBeCloseTo(1 / LAYER_SCALE); // output weights
    expect(genes.at(-1)).toBe(1); // output biases were not scaled
    // a zero scale freezes a gene; no scale is the old behaviour (same random draws)
    const g = new Float64Array(4);
    mutateInPlace(g, 1, 0.5, new Rng(1), [0, 1, 0, 1]);
    expect(g[0]).toBe(0);
    expect(g[2]).toBe(0);
    const a = new Float64Array(4);
    const b = new Float64Array(4);
    mutateInPlace(a, 0.5, 0.2, new Rng(3));
    mutateInPlace(b, 0.5, 0.2, new Rng(3), [1, 1, 1, 1]);
    expect(Array.from(b)).toEqual(Array.from(a));
  });

  it('buying the second layer sets the scales, and they are saved', () => {
    const clan = Clan.create(17);
    clan.gold = 100_000;
    clan.buy('layers');
    expect(clan.shape.sizes).toEqual([DELVE_INPUTS, 12, 12, 5]);
    expect(clan.layerScales[1]).toEqual({ w: LAYER_SCALE, b: LAYER_SCALE });
    const back = Clan.fromJSON(JSON.parse(JSON.stringify(clan.toJSON())));
    expect(back.layerScales).toEqual(clan.layerScales);
    clan.step(); // breeding with the scales works
    expect(clan.members[clan.members.length - 1]!.genome.length).toBe(clan.members[0]!.genome.length);
  });

  it('one more layer changes the answers only slightly', () => {
    const rng = new Rng(6);
    const shape = delveShape([12]);
    const genome = encode(createNetwork(shape, rng));
    const deeper = addHiddenLayer(genome, shape);
    expect(deeper.shape.sizes).toEqual([96, 12, 12, 5]);
    let same = 0;
    for (let k = 0; k < 200; k += 1) {
      const input = Array.from({ length: DELVE_INPUTS }, () => (rng.chance(0.3) ? 1 : 0));
      const a = forward(decode(genome, shape), input).output;
      const b = forward(decode(deeper.genome, deeper.shape), input).output;
      if (argmax(a) === argmax(b)) same += 1;
    }
    expect(same / 200).toBeGreaterThan(0.95);
  });
});

describe('infinite mine: the clan', () => {
  it('saves and resumes exactly where it was', () => {
    const clan = Clan.create(11);
    clan.step();
    clan.step();
    const copy = Clan.fromJSON(JSON.parse(JSON.stringify(clan.toJSON())));
    expect(copy.generation).toBe(2);
    expect(copy.gold).toBe(clan.gold);
    expect(copy.members.map((m) => memberName(m))).toEqual(clan.members.map((m) => memberName(m)));
    const a = clan.step();
    const b = copy.step();
    expect(b.best).toBe(a.best);
    expect(b.mean).toBe(a.mean);
    expect(Array.from(copy.members[7]!.genome)).toEqual(Array.from(clan.members[7]!.genome));
  });

  it('games played elsewhere and in another order give the same generation (the base of the worker pool)', () => {
    // like a worker: it builds its own levels from the keys and plays in reverse order
    const elsewhere: Evaluator = {
      evaluate(batch) {
        const { seed, shape, upgrades } = batch.context;
        const out: BatchOutcomes = batch.genomes.map(() => []);
        for (let g = batch.genomes.length - 1; g >= 0; g -= 1) {
          for (let l = batch.levels.length - 1; l >= 0; l -= 1) {
            const key = batch.levels[l]!;
            out[g]![l] = outcomeOf(playGame(batch.genomes[g]!, shape, upgrades, generateLevel(seed, key.level, key.kind, key.variant)));
          }
        }
        return out;
      },
    };
    const here = Clan.create(21);
    const there = Clan.create(21);
    // EXAM_EVERY + 1 generations: at least one exam and one generation without
    for (let i = 0; i <= CLAN_RULES.EXAM_EVERY; i += 1) {
      const a = here.step();
      const exam = there.scoreTraining(elsewhere.evaluate(there.trainingBatch()));
      const b = there.finishGeneration(exam ? elsewhere.evaluate(exam) : null);
      expect(b).toEqual(a);
    }
    expect(here.exam).not.toBeNull();
    expect(there.members.map((m) => Array.from(m.genome))).toEqual(here.members.map((m) => Array.from(m.genome)));
    expect(there.gold).toBe(here.gold);
  }, 30_000); // 12 real generations

  it('a save from before the "visited" senses is converted, with the same choices', () => {
    const clan = Clan.create(16);
    clan.step();
    const save = JSON.parse(JSON.stringify(clan.toJSON()));
    // rebuild the old 92-input layout: drop the 4 "visited" columns of the first layer
    const keep = DELVE_LABELS.map((l, i) => (l.startsWith('visited ') ? -1 : i)).filter((i) => i >= 0);
    const hidden = save.hidden[0];
    save.members = save.members.map((m: { genome: string }) => {
      const g = genomeFromBase64(m.genome);
      const old = new Float64Array(g.length - 4 * hidden);
      for (let r = 0; r < hidden; r += 1) keep.forEach((c, j) => (old[r * keep.length + j] = g[r * DELVE_INPUTS + c]!));
      old.set(g.subarray(hidden * DELVE_INPUTS), hidden * keep.length);
      return { ...m, genome: genomeToBase64(old) };
    });
    delete save.inputs;
    save.exam = null;
    const loaded = Clan.fromJSON(save);
    expect(loaded.shape.sizes[0]).toBe(DELVE_INPUTS);
    const level = clan.level(1, 'exam', 2);
    // the converted genome gives the same game as the original with the visited weights at zero
    const original = clan.members[0]!.genome.slice();
    for (let r = 0; r < hidden; r += 1) for (const c of [0, 1, 2, 3].map((k) => DELVE_LABELS.indexOf(['visited N', 'visited E', 'visited S', 'visited W'][k]!))) original[r * DELVE_INPUTS + c] = 0;
    expect(Array.from(loaded.members[0]!.genome)).toEqual(Array.from(original));
    expect(loaded.play(loaded.members[0]!.genome, level)).toEqual(clan.play(original, level));
  });

  it('children have a given name and the parent\'s lineage', () => {
    const clan = Clan.create(12);
    clan.step();
    const child = clan.members.find((m) => m.numeral === 2)!;
    expect(child.given).not.toBe(child.lineage);
    expect(memberName(child)).toBe(`${child.given} of ${child.lineage}`);
    expect(memberName({ given: 'Durin', lineage: 'Durin' })).toBe('Durin');
  });

  it('the shop: you pay, the brain grows without changing choices, the clan gets bigger', () => {
    const clan = Clan.create(13);
    expect(clan.buy('neurons').ok).toBe(false); // no gold
    clan.gold = 10_000;
    const level = clan.level(1, 'exam', 0);
    const before = clan.play(clan.members[0]!.genome, level);
    expect(clan.buy('neurons').ok).toBe(true);
    expect(clan.shape.sizes).toEqual([96, 16, 5]);
    expect(clan.play(clan.members[0]!.genome, level)).toEqual(before);
    expect(clan.gold).toBe(10_000 - 150);
    clan.buy('clan');
    expect(clan.members.length).toBe(120);
    clan.buy('memory');
    expect(clan.buy('memory').ok).toBe(false); // can only be bought once
    expect(clan.upgrades.memory).toBe(true);
  });

  it('you descend only with skill and gold; the champion enters the hall of fame', () => {
    const clan = Clan.create(14);
    for (let i = 0; i < CLAN_RULES.EXAM_EVERY; i += 1) clan.step();
    expect(clan.exam?.level).toBe(1);
    clan.exam = { ...clan.exam!, rate: 1 }; passExams(clan);
    clan.gold = 0;
    expect(clan.descend()).toBe(false);
    clan.gold = levelCost(1) + 5;
    expect(clan.descend()).toBe(true);
    expect(clan.frontier).toBe(2);
    expect(clan.gold).toBe(5);
    expect(clan.hall).toHaveLength(1);
    expect(clan.gate().rate).toBeNull(); // the new level needs a new exam
    // from here on, one review map from level 1
    expect(clan.trainLevels().map((l) => l.params.level)).toEqual([2, 2, 1]);
  });

  it('the descent is decided on the mean of the last EXAM_WINDOW exams of the level, not on one', () => {
    const clan = Clan.create(14);
    clan.gold = 1e6;
    for (let i = 0; i < CLAN_RULES.EXAM_EVERY; i += 1) clan.step();
    // one exam is not enough, however good
    clan.exam = { ...clan.exam!, rate: 1 };
    const recent = (clan as unknown as { recentExams: Array<{ level: number; rate: number }> });
    recent.recentExams = [{ level: 1, rate: 1 }];
    expect(clan.gate()).toMatchObject({ rate: null, exams: 1, skillOk: false });
    // four exams: their mean decides
    recent.recentExams = [0.1, 0.2, 0.6, 0.3].map((rate) => ({ level: 1, rate }));
    expect(clan.gate().rate).toBeCloseTo(0.3, 10);
    expect(clan.gate().skillOk).toBe(requiredRate(1) <= 0.3);
    recent.recentExams = [0.05, 0.05, 0.05, 0.9].map((rate) => ({ level: 1, rate }));
    expect(clan.gate().skillOk).toBe(false); // a lucky last exam doesn't open the level
    // exams of another level don't count, and the window survives a save
    recent.recentExams = [{ level: 2, rate: 1 }, ...[0.5, 0.5, 0.5, 0.5].map((rate) => ({ level: 1, rate }))].slice(-CLAN_RULES.EXAM_WINDOW);
    expect(clan.gate().exams).toBe(4);
    expect(Clan.fromJSON(JSON.parse(JSON.stringify(clan.toJSON()))).gate()).toEqual(clan.gate());
    // the real exams fill the window
    const fresh = Clan.create(14);
    for (let i = 0; i < CLAN_RULES.EXAM_EVERY * CLAN_RULES.EXAM_WINDOW; i += 1) fresh.step();
    expect(fresh.gate().exams).toBe(CLAN_RULES.EXAM_WINDOW);
    expect(fresh.gate().rate).not.toBeNull();
  }, 30_000); // 20 real generations

  it('a clan can be moved to a deep level for experiments, keeping its brains and losing its story', () => {
    const clan = Clan.create(16);
    for (let i = 0; i < CLAN_RULES.EXAM_EVERY; i += 1) clan.step();
    passExams(clan);
    const genomes = clan.members.map((m) => Array.from(m.genome));
    clan.moveTo(300);
    expect(clan.frontier).toBe(300);
    expect(clan.exam).toBeNull();
    expect(clan.gate()).toMatchObject({ level: 300, exams: 0, rate: null, skillOk: false });
    expect(clan.members.map((m) => Array.from(m.genome))).toEqual(genomes);
    clan.forgetStory();
    expect([clan.history, clan.chronicle, clan.hall, clan.takeEvents()]).toEqual([[], [], [], []]);
    const copy = Clan.fromJSON(JSON.parse(JSON.stringify(clan.toJSON())));
    expect(copy.frontier).toBe(300);
    expect(copy.trainLevels().map((l) => l.params.level)).toContain(300);
    expect(() => clan.moveTo(0)).toThrow(RangeError);
  });

  it('a lesson: the champion learns from the moves and the student joins the clan', () => {
    const clan = Clan.create(15);
    const rng = new Rng(1);
    const demos = Array.from({ length: 60 }, () => {
      const input = Array.from({ length: DELVE_INPUTS }, () => (rng.chance(0.2) ? 1 : 0));
      return { input, action: input[0] === 1 ? 1 : 3 };
    });
    const result = clan.teach(demos);
    expect(result.accuracy).toBeGreaterThan(0.9);
    expect(clan.members.length).toBe(CLAN_RULES.POPULATION);
    expect(clan.chronicle.at(-1)!.kind).toBe('lesson');
  });
});

describe('infinite mine: engine and screen', () => {
  it('the background engine loads, buys, saves', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'delve-'));
    const path = join(dir, 'clan.json');
    const messages: HostResponse[] = [];
    const handle = createDelveHost((m) => messages.push(m));
    handle({ type: 'start', savePath: path, seed: 3, fresh: true });
    handle({ type: 'pause', paused: true });
    expect(existsSync(path)).toBe(true);
    expect(messages.some((m) => m.type === 'view')).toBe(true);
    handle({ type: 'buy', id: 'memory' });
    expect(messages.find((m) => m.type === 'message')).toMatchObject({ bad: true });
    handle({ type: 'descend' });
    expect(messages.filter((m) => m.type === 'message').at(-1)).toMatchObject({ bad: true });
    handle({ type: 'save' });
    expect(messages.at(-1)).toMatchObject({ type: 'saved', path });
    expect(loadClan(path)?.seed).toBe(3);
    rmSync(dir, { recursive: true });
  });

  it('the clan descends by itself as soon as it is ready; with manual descent it waits', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'delve-'));
    const path = join(dir, 'clan.json');
    const ready = (): Clan => {
      const clan = Clan.create(21);
      for (let i = 0; i < CLAN_RULES.EXAM_EVERY; i += 1) clan.step();
      clan.exam = { ...clan.exam!, rate: 1 }; passExams(clan);
      clan.gold = 10_000;
      return clan;
    };
    const run = async (auto: boolean): Promise<number> => {
      const clan = ready();
      clan.autoDescend = auto;
      saveClan(clan, path);
      let frontier = 1;
      let views = 0;
      const handle = createDelveHost((m) => {
        if (m.type === 'view') {
          frontier = m.view.frontier;
          views += 1;
        }
      });
      handle({ type: 'start', savePath: path, seed: 21, fresh: false });
      while (views < 3) await new Promise((r) => setTimeout(r, 20)); // a couple of generations
      handle({ type: 'pause', paused: true });
      return frontier;
    };
    expect(await run(true)).toBe(2);
    expect(await run(false)).toBe(1);
    expect(loadClan(path)?.autoDescend).toBe(false);
    rmSync(dir, { recursive: true });
  }, 30_000); // a few real generations at the fixed pace

  it('draws the infinite mine screen', () => {
    const app = new DelveApp({ savePath: '/dev/null', seed: 2, fresh: true, colorMode: 'truecolor' });
    const text = app.snapshot(5, 20, 132, 34).replace(/\x1b\[[0-9;?]*[a-zA-Z]/g, '');
    expect(text).toContain('Infinite mine');
    expect(text).toContain('to descend to level 2');
    expect(text).toMatch(/ladder found ▼|searching for the ladder/);
    expect(text).toContain('chronicle');
  });

  it('the keys: shop, lesson with recorded moves, help', () => {
    const app = new DelveApp({ savePath: '/dev/null', seed: 4, fresh: true, colorMode: '256' });
    app.snapshot(1, 0, 132, 34);
    // the private methods, without terminal or worker
    const ui = app as unknown as {
      onKey(str: string, key: { name?: string }): void;
      draw(w: number, h: number): Screen;
      lesson: { demos: unknown[] } | null;
    };
    const text = (): string => ui.draw(132, 34).render().replace(/\x1b\[[0-9;?]*[a-zA-Z]/g, '');
    ui.onKey('b', {});
    expect(text()).toContain('shop');
    expect(text()).toContain('canary');
    ui.onKey('', { name: 'escape' });
    expect(text()).not.toContain('canary');
    ui.onKey('g', {});
    expect(ui.lesson).not.toBeNull();
    ui.onKey('', { name: 'down' });
    ui.onKey('', { name: 'right' });
    ui.onKey('s', { name: 's' });
    expect(ui.lesson!.demos).toHaveLength(3);
    expect(text()).toContain('you lead');
    ui.onKey('', { name: 'escape' });
    expect(ui.lesson).toBeNull();
    ui.onKey('?', {});
    expect(text()).toContain('help');
  });

  it('the stage map fills the window; training keeps 40×30', () => {
    expect(stageLayout(132, 34)).toEqual({ cellWidth: 2, framed: true, panelW: 38, map: { width: 42, height: 28 } });
    expect(stageLayout(200, 60)?.map).toEqual({ width: 72, height: 54 });
    expect(stageLayout(100, 30)).toMatchObject({ cellWidth: 2, framed: false, map: { width: 31, height: 28 } });
    expect(stageLayout(70, 26)).toMatchObject({ cellWidth: 1, map: { width: 32, height: 24 } });
    expect(stageLayout(60, 20)).toBeNull();
    // a bigger stage is the same level with more room: same parameters, its own layout
    const standard = generateLevel(9, 6, 'exam', 0);
    const wide = generateLevel(9, 6, 'exam', 0, { width: 72, height: 54 });
    const sameSize = generateLevel(9, 6, 'exam', 0, { width: 40, height: 30 });
    expect(wide.map.grid.width).toBe(72);
    expect(wide.params.ladderDistance).toBe(standard.params.ladderDistance);
    expect(sameSize.map.grid.cells).toEqual(standard.map.grid.cells); // 40×30 is the standard map
  });

  it('stage levels of any size are solvable', () => {
    for (const size of [{ width: 30, height: 24 }, { width: 72, height: 54 }, { width: 120, height: 70 }]) {
      for (const n of [1, 7, 12, 18]) {
        const level = generateLevel(4, n, 'exam', 1, size);
        expect(perfectRun(level, true).escaped, `${size.width}×${size.height} level ${n}`).toBe(true);
      }
    }
  });

  it('before and after: every third game on stage races the champion the clan had on arrival', () => {
    const app = new DelveApp({ savePath: '/dev/null', seed: 8, fresh: true, colorMode: '256' });
    app.snapshot(12, 0, 132, 34);
    const ui = app as unknown as {
      variant: number;
      beforeAfterRival(): { beforeAfter: boolean; caption: string } | undefined;
      newShowcase(r?: unknown): { run: { world: { dwarves: unknown[] } }; raceWith?: { beforeAfter: boolean } } | null;
      showcase: unknown;
      draw(w: number, h: number): Screen;
    };
    ui.variant = 0;
    expect(ui.beforeAfterRival()).toBeUndefined();
    ui.variant = 2;
    const rival = ui.beforeAfterRival()!;
    expect(rival.beforeAfter).toBe(true);
    expect(rival.caption).toContain('generation 0');
    ui.showcase = ui.newShowcase(rival);
    expect((ui.showcase as { run: { world: { dwarves: unknown[] } } }).run.world.dwarves).toHaveLength(2);
    const text = ui.draw(132, 34).render().replace(/\x1b\[[0-9;?]*[a-zA-Z]/g, '');
    expect(text).toContain('before and after');
    expect(text).toContain('how games end');
  });
});

describe('infinite mine: what the clan has learned', () => {
  it('every generation records how the frontier games ended', () => {
    const clan = Clan.create(31);
    clan.step();
    const o = clan.history.at(-1)!.outcomes!;
    expect(o.arrived + o.energy + o.drowned + o.collapse + o.timeout).toBeCloseTo(1, 10);
  });

  it('the champion on arrival is kept for the before/after race, also in the save', () => {
    const clan = Clan.create(32);
    expect(clan.levelStart).toMatchObject({ level: 1, generation: 0 });
    for (let i = 0; i < CLAN_RULES.EXAM_EVERY; i += 1) clan.step();
    clan.exam = { ...clan.exam!, rate: 1 }; passExams(clan);
    clan.gold = 1000;
    clan.descend();
    expect(clan.levelStart).toMatchObject({ level: 2, generation: CLAN_RULES.EXAM_EVERY });
    expect(Clan.fromJSON(JSON.parse(JSON.stringify(clan.toJSON()))).levelStart).toEqual(clan.levelStart);
  });

  it('a big drop of a cause of death becomes a "learned" line in the chronicle, once', () => {
    const clan = Clan.create(33);
    const at = (drowned: number, arrived: number): HistoryPoint => ({
      g: 0, level: 1, best: 0, mean: 0, arrive: arrived, income: 0,
      outcomes: { arrived, energy: 1 - drowned - arrived, drowned, collapse: 0, timeout: 0 },
    });
    clan.history = [...Array.from({ length: 10 }, () => at(0.4, 0.1)), ...Array.from({ length: 10 }, () => at(0.05, 0.6))];
    const learned = (clan as unknown as { learnedEvents(): void });
    learned.learnedEvents();
    learned.learnedEvents();
    const lines = clan.chronicle.filter((e) => e.kind === 'learned').map((e) => e.text);
    expect(lines).toHaveLength(2);
    expect(lines.join(' ')).toContain('fords');
    expect(lines.join(' ')).toContain('10% → 60%');
  });

  it('the exam is a count; the stage shows the exam champion; a descent replays its arrival', () => {
    expect(EXAM_ATTEMPTS).toBe(160);
    expect(examNeeded(1)).toBe(48); // 30% of 160
    // a clan whose exam champion reaches the ladder at least once
    const clan = Clan.create(1);
    while (!(clan.exam && clan.exam.champion.arrivals > 0) && clan.generation < 120) clan.step();
    expect(clan.exam!.champion.arrivals).toBeGreaterThan(0);
    const app = new DelveApp({ savePath: '/dev/null', seed: 1, fresh: true, colorMode: '256' });
    app.snapshot(0, 0, 132, 34, clan);
    const ui = app as unknown as {
      showcase: { names: string[]; descent?: { from: number; to: number }; run: { run(): void; result(i: number): { arrived: boolean } } } | null;
      view: unknown;
      stageSize: { width: number; height: number };
      descentShowcase(from: number): typeof ui.showcase;
      draw(w: number, h: number): Screen;
    };
    expect(ui.showcase!.names[0]).toMatch(/· exam \d+\/16/);
    const text = ui.draw(132, 34).render().replace(/\x1b\[[0-9;?]*[a-zA-Z]/g, '');
    expect(text).toMatch(/exam .* \d+\/160 ≥48/);
    // the clan goes down: the exam champion enters the hall and replays an arrival
    clan.exam = { ...clan.exam!, rate: 1 }; passExams(clan);
    clan.gold = 1000;
    clan.descend();
    ui.view = clanView(clan);
    ui.stageSize = { width: 40, height: 30 }; // the exam maps themselves: it surely arrives on one
    const descent = ui.descentShowcase(1)!;
    expect(descent.descent).toEqual({ from: 1, to: 2 });
    descent.run.run();
    expect(descent.run.result(0).arrived).toBe(true);
  }, 60_000);
});
