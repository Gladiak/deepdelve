import { describe, expect, it } from 'vitest';
import { brainShape, mlpBrainFromGenome, type Brain } from '../src/agent/brain.ts';
import { readSensors, INPUT_LABELS, nearestGold, ENERGY_INPUT, GOLD_DX_INPUT, GOLD_DY_INPUT, sensorLayout } from '../src/agent/sensors.ts';
import { BRAIN_SHAPE, DEEP_CONFIG, DEFAULT_SIM_CONFIG, INPUT_SIZE, SENSORS, WORLD, type SimConfig } from '../src/config.ts';
import { computeFitness } from '../src/evo/fitness.ts';
import { mutateInPlace, onePointCrossover, tournamentSelect, uniformCrossover } from '../src/evo/operators.ts';
import { Population } from '../src/evo/population.ts';
import { createNetwork, encode } from '../src/nn/network.ts';
import { Rng } from '../src/rng.ts';
import { evaluateGenome, evaluatePopulation, mapsFor, Match } from '../src/sim/evaluate.ts';
import { parseGenomeFile, toGenomeFile } from '../src/sim/genomeFile.ts';
import { createWorld } from '../src/world/world.ts';
import { mapFromAscii } from './helpers.ts';

describe('sensors', () => {
  it('35 labeled inputs', () => {
    expect(INPUT_SIZE).toBe(35);
    expect(INPUT_LABELS).toHaveLength(35);
    expect(INPUT_LABELS[0]).toBe('N:empty');
    expect(INPUT_LABELS[ENERGY_INPUT]).toBe('energy');
  });

  it('one-hot of the neighbors, bedrock = all zeros', () => {
    // N = dirt, E = gold, S = mushroom, W = bedrock, empty diagonals
    const world = createWorld(mapFromAscii([
      '#####',
      '#.d.#',
      '##@g#',
      '#.m.#',
      '#####',
    ]));
    const input = readSensors(world, world.dwarves[0]!);
    const cell = (dir: number): number[] => Array.from(input.slice(dir * 4, dir * 4 + 4));
    expect(cell(0)).toEqual([0, 1, 0, 0]); // N: diggable
    expect(cell(1)).toEqual([1, 0, 0, 0]); // NE: empty
    expect(cell(2)).toEqual([0, 0, 1, 0]); // E: gold
    expect(cell(4)).toEqual([0, 0, 0, 1]); // S: mushroom
    expect(cell(6)).toEqual([0, 0, 0, 0]); // W: bedrock
    expect(input[ENERGY_INPUT]).toBe(1);
  });

  it('direction of the nearest gold within the radius, normalized', () => {
    const world = createWorld(mapFromAscii([
      '##########',
      '#@.......#',
      '#........#',
      '#....g...#',
      '##########',
    ]));
    const input = readSensors(world, world.dwarves[0]!, { ...SENSORS, GOLD_SENSE_RADIUS: 8 });
    expect(input[GOLD_DX_INPUT]).toBeCloseTo(4 / 8);
    expect(input[GOLD_DY_INPUT]).toBeCloseTo(2 / 8);

    const blind = readSensors(world, world.dwarves[0]!, { ...SENSORS, GOLD_SENSE_RADIUS: 3 });
    expect(blind[GOLD_DX_INPUT]).toBe(0);
    expect(blind[GOLD_DY_INPUT]).toBe(0);
  });

  it('nearestGold picks the nearest ring', () => {
    const { grid } = mapFromAscii([
      '#######',
      '#g....#',
      '#.....#',
      '#..@.g#',
      '#######',
    ]);
    expect(nearestGold(grid, { x: 3, y: 3 }, 5)).toEqual({ x: 5, y: 3 });
  });
});

describe('fitness', () => {
  it('follows the formula in DESIGN.md §5.3', () => {
    const stats = { gold: 3, explored: 40, idleTicks: 20, ticksAlive: 100, digs: 10, mushrooms: 1 };
    expect(computeFitness(stats)).toBeCloseTo(10 * 3 + 0.1 * 40 - 0.05 * 20);
  });
});

describe('operators', () => {
  it('tournament with a large k almost always picks the best', () => {
    const rng = new Rng(1);
    const fitness = [1, 5, 3, 2];
    const wins = Array.from({ length: 200 }, () => tournamentSelect(fitness, 20, rng)).filter((i) => i === 1);
    expect(wins.length).toBeGreaterThan(195);
  });

  it('tournament with k = 1 is a uniform choice', () => {
    const rng = new Rng(2);
    const picks = new Set(Array.from({ length: 200 }, () => tournamentSelect([1, 2, 3, 4], 1, rng)));
    expect(picks.size).toBe(4);
  });

  it('uniform crossover: every gene comes from one of the two parents', () => {
    const a = new Float64Array(50).fill(1);
    const b = new Float64Array(50).fill(2);
    const child = uniformCrossover(a, b, new Rng(3));
    expect([...child].every((v) => v === 1 || v === 2)).toBe(true);
    expect(child.includes(1) && child.includes(2)).toBe(true);
  });

  it('one-point crossover: prefix from a, suffix from b', () => {
    const a = new Float64Array(10).fill(1);
    const b = new Float64Array(10).fill(2);
    const child = [...onePointCrossover(a, b, new Rng(4))];
    const cut = child.indexOf(2);
    expect(cut).toBeGreaterThan(0);
    expect(child.slice(0, cut).every((v) => v === 1)).toBe(true);
    expect(child.slice(cut).every((v) => v === 2)).toBe(true);
  });

  it('mutation: rate 0 changes nothing, rate 1 changes everything', () => {
    const genome = new Float64Array(30).fill(0.5);
    expect(mutateInPlace(genome, 0, 0.3, new Rng(5))).toBe(0);
    expect([...genome].every((v) => v === 0.5)).toBe(true);
    expect(mutateInPlace(genome, 1, 0.3, new Rng(5))).toBe(30);
    expect([...genome].every((v) => v !== 0.5)).toBe(true);
  });
});

describe('evaluation', () => {
  it('same genome, same map → same fitness', () => {
    const genome = encode(createNetwork(BRAIN_SHAPE, new Rng(10)));
    const maps = mapsFor(1, 0);
    expect(evaluateGenome(genome, maps).fitness).toBe(evaluateGenome(genome, maps).fitness);
  });

  it('a match ends within MAX_TICKS and records the activations', () => {
    const genome = encode(createNetwork(BRAIN_SHAPE, new Rng(11)));
    const match = new Match(mapsFor(1, 0)[0]!, [mlpBrainFromGenome(genome, DEFAULT_SIM_CONFIG)]);
    expect(match.step()).toBe(true);
    const trace = match.last[0]!.decision.trace;
    expect(trace.kind === 'mlp' && trace.forward.activations).toHaveLength(3);
    match.run();
    expect(match.done).toBe(true);
    expect(match.world.tick).toBeLessThanOrEqual(WORLD.MAX_TICKS);
    expect(match.step()).toBe(false);
  });
});

describe('population', () => {
  const small: SimConfig = {
    ...DEFAULT_SIM_CONFIG,
    evolution: { ...DEFAULT_SIM_CONFIG.evolution, POPULATION: 20, ELITE: 2 },
  };

  it('is reproducible: same seed → same statistics', () => {
    const run = (): number[] => {
      const pop = new Population(7, small);
      return [pop.step(), pop.step(), pop.step()].map((r) => r.stats.max);
    };
    expect(run()).toEqual(run());
  });

  it('keeps its size and preserves the elite unchanged', () => {
    const pop = new Population(8, small);
    const result = pop.step();
    expect(pop.individuals).toHaveLength(20);
    expect(pop.generation).toBe(1);
    expect(pop.individuals[0]!.genome).toEqual(result.ranked[0]!.genome);
    expect(pop.individuals[1]!.genome).toEqual(result.ranked[1]!.genome);
    // copies, not aliases
    expect(pop.individuals[0]!.genome).not.toBe(result.ranked[0]!.genome);
  });

  it('ordered statistics: max ≥ median ≥ min', () => {
    const { stats, ranked } = new Population(9, small).step();
    expect(stats.max).toBeGreaterThanOrEqual(stats.median);
    expect(stats.median).toBeGreaterThanOrEqual(stats.min);
    for (let i = 1; i < ranked.length; i += 1) {
      expect(ranked[i - 1]!.fitness).toBeGreaterThanOrEqual(ranked[i]!.fitness);
    }
  });

  it('the best does not get worse on the map it was selected on (elitism)', () => {
    const pop = new Population(12, small);
    const first = pop.step();
    // the elite re-evaluated on the maps of generation 0 gets the same fitness
    const again = evaluateGenome(pop.individuals[0]!.genome, mapsFor(12, 0, small), small);
    expect(again.fitness).toBe(first.stats.max);
  });
});

describe('genome file', () => {
  it('saves and reloads the same genome', () => {
    const genome = encode(createNetwork(BRAIN_SHAPE, new Rng(13)));
    const json = JSON.parse(JSON.stringify(toGenomeFile(genome, BRAIN_SHAPE, { runSeed: 1, generation: 5 })));
    const loaded = parseGenomeFile(json);
    expect(loaded.genome).toEqual(genome);
    expect(loaded.shape).toEqual(BRAIN_SHAPE);
    expect(loaded.meta.generation).toBe(5);
  });

  it('rejects invalid files with a clear message', () => {
    expect(() => parseGenomeFile(null)).toThrow();
    expect(() => parseGenomeFile({ format: 'altro' })).toThrow(/format/);
    const file = toGenomeFile(new Float64Array(497), BRAIN_SHAPE);
    expect(() => parseGenomeFile({ ...file, genome: [1, 2, 3] })).toThrow(/parameters/);
  });
});

describe('deep scenario (phase 4)', () => {
  it('sensors: 6 categories per neighbor + energy, gold, mushroom, water, danger, nearby dwarves', () => {
    const layout = sensorLayout(DEEP_CONFIG.sensors);
    expect(layout.size).toBe(8 * 6 + 3 + 2 + 3);
    expect(layout.labels.slice(-3)).toEqual(['in water', 'danger', 'dwarves near']);
  });

  it('the brain shape includes the memory', () => {
    expect(brainShape(DEFAULT_SIM_CONFIG).sizes).toEqual([35, 12, 5]);
    expect(brainShape(DEEP_CONFIG).sizes).toEqual([56 + 5, 12, 5]);
    const hidden = { ...DEEP_CONFIG, sensors: { ...DEEP_CONFIG.sensors, MEMORY: 'hidden' as const } };
    expect(brainShape(hidden).sizes).toEqual([56 + 12, 12, 5]);
  });

  it('memory "hidden": the same input gives different outputs if the past differs, reset clears it', () => {
    const config = { ...DEEP_CONFIG, sensors: { ...DEEP_CONFIG.sensors, MEMORY: 'hidden' as const } };
    const genome = encode(createNetwork(brainShape(config), new Rng(21)));
    const brain = mlpBrainFromGenome(genome, config);
    const sensors = new Float64Array(56).fill(0.3);
    const first = Array.from(brain.think(sensors).outputs);
    const second = Array.from(brain.think(sensors).outputs);
    expect(second).not.toEqual(first);
    brain.reset();
    expect(Array.from(brain.think(sensors).outputs)).toEqual(first);
  });

  it('memory "action": the previous move is fed back as one-hot', () => {
    const config = { ...DEEP_CONFIG, sensors: { ...DEEP_CONFIG.sensors, MEMORY: 'action' as const } };
    const brain = mlpBrainFromGenome(encode(createNetwork(brainShape(config), new Rng(22))), config);
    const sensors = new Float64Array(56);
    const d1 = brain.think(sensors);
    const d2 = brain.think(sensors);
    expect(Array.from(d1.input.slice(56))).toEqual([0, 0, 0, 0, 0]);
    expect(d2.input[56 + d1.actionIndex]).toBe(1);
  });

  it('competition: every individual plays one match per map, in reproducible groups', () => {
    const config: SimConfig = { ...DEEP_CONFIG, evolution: { ...DEEP_CONFIG.evolution, COMPETITORS: 4, EVAL_MAPS: 2 } };
    const genomes = Array.from({ length: 8 }, (_, i) => encode(createNetwork(brainShape(config), new Rng(100 + i))));
    const maps = mapsFor(3, 0, config);
    const run = () => evaluatePopulation((i) => mlpBrainFromGenome(genomes[i]!, config), 8, maps, config, 42);
    const a = run();
    expect(a).toHaveLength(8);
    expect(a.every((e) => e.perMap.length === 2)).toBe(true);
    expect(run().map((e) => e.fitness)).toEqual(a.map((e) => e.fitness));
  });

  it('saves and reloads a deep-scenario genome with its memory', () => {
    const config = DEEP_CONFIG;
    const genome = encode(createNetwork(brainShape(config), new Rng(5)));
    const loaded = parseGenomeFile(JSON.parse(JSON.stringify(toGenomeFile(genome, brainShape(config), {}, 'deep', 'action'))));
    expect(loaded.scenario).toBe('deep');
    expect(loaded.config.sensors.MEMORY).toBe('action');
    expect(() => parseGenomeFile({ ...toGenomeFile(genome, brainShape(config), {}, 'deep', 'action'), memory: 'hidden' })).toThrow(/requires/);
  });
});

describe('alternative views (phase 5)', () => {
  it('5×5: 24 cells × 4 categories', () => {
    const layout = sensorLayout({ ...SENSORS, VIEW: 'grid5' });
    expect(layout.size).toBe(24 * 4 + 3);
    expect(layout.labels[0]).toBe('-2,-2:empty');
  });

  it('rays: per direction, free space and proximity of the first cell of each category', () => {
    const config = { ...SENSORS, VIEW: 'rays' as const, RAY_LENGTH: 4 };
    const layout = sensorLayout(config);
    expect(layout.size).toBe(8 * 4 + 3); // free, diggable, gold, mushroom
    expect(layout.labels.slice(0, 4)).toEqual(['N→free', 'N→dig', 'N→gold', 'N→food']);
    // to the east: 2 free cells, then dirt, then gold at distance 4
    const world = createWorld(mapFromAscii([
      '#########',
      '#@..dg..#',
      '#########',
    ]));
    const input = readSensors(world, world.dwarves[0]!, config);
    const east = 2 * 4; // E is the third direction
    expect(input[east]).toBeCloseTo(2 / 4); // free
    expect(input[east + 1]).toBeCloseTo((4 - 3 + 1) / 4); // dirt at distance 3
    expect(input[east + 2]).toBeCloseTo((4 - 4 + 1) / 4); // gold at distance 4
    expect(input[east + 3]).toBe(0); // no mushroom
    // to the north there is bedrock right away: all zeros
    expect(Array.from(input.slice(0, 4))).toEqual([0, 0, 0, 0]);
  });
});

describe('matches with different sensors', () => {
  it('in the same mine every dwarf receives input in its own format', () => {
    const seen: Float64Array[][] = [[], []];
    const spy = (k: number): Brain => ({
      kind: 'mlp',
      inputLabels: [],
      reset: () => undefined,
      think: (sensors) => {
        seen[k]!.push(sensors);
        return { action: 'IDLE', actionIndex: 4, outputs: new Float64Array(5), input: sensors, trace: { kind: 'graph', nodes: [], edges: [] } };
      },
    });
    const map = mapFromAscii(['#########', '#@..dg..#', '#########']);
    const rays = { ...SENSORS, VIEW: 'rays' as const, RAY_LENGTH: 4 };
    const match = new Match(map, [spy(0), spy(1)], DEFAULT_SIM_CONFIG, [SENSORS, rays]);
    match.step();
    // the neighboring cells do not change after an idle tick: we compare only those (the energy does change)
    expect(Array.from(seen[0]![0]!.slice(0, 32))).toEqual(Array.from(readSensors(match.world, match.dwarf(0), SENSORS).slice(0, 32)));
    expect(seen[1]![0]![2 * 4]).toBeCloseTo(2 / 4); // east ray: 2 free cells
    expect(seen[0]![0]![2 * 4]).toBe(1); // 3×3 view: the cell to the east is empty
  });
});
