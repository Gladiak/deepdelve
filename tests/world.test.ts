import { describe, expect, it } from 'vitest';
import { DEEP_CONFIG, MAP, WORLD, type WorldConfig } from '../src/config.ts';
import { countTiles, getTile } from '../src/world/grid.ts';
import { generateMap } from '../src/world/mapgen.ts';
import { Tile } from '../src/world/tiles.ts';
import { applyAction, createWorld, inCollapseZone, isOver, stepWorld } from '../src/world/world.ts';
import { mapFromAscii } from './helpers.ts';

describe('mapgen', () => {
  it('same seed → same map, different seed → different map', () => {
    expect(generateMap(7).grid.cells).toEqual(generateMap(7).grid.cells);
    expect(generateMap(7).grid.cells).not.toEqual(generateMap(8).grid.cells);
  });

  it('has the configured size and the bedrock border', () => {
    const { grid } = generateMap(1);
    expect(grid.width).toBe(WORLD.WIDTH);
    expect(grid.height).toBe(WORLD.HEIGHT);
    for (let x = 0; x < grid.width; x += 1) {
      expect(getTile(grid, x, 0)).toBe(Tile.BEDROCK);
      expect(getTile(grid, x, grid.height - 1)).toBe(Tile.BEDROCK);
    }
    for (let y = 0; y < grid.height; y += 1) {
      expect(getTile(grid, 0, y)).toBe(Tile.BEDROCK);
      expect(getTile(grid, grid.width - 1, y)).toBe(Tile.BEDROCK);
    }
    // no bedrock inside
    expect(countTiles(grid, Tile.BEDROCK)).toBe(2 * grid.width + 2 * (grid.height - 2));
  });

  it('the start is in the center, in an empty 3×3 cave', () => {
    for (const seed of [1, 2, 3, 4, 5]) {
      const { grid, start } = generateMap(seed);
      expect(start).toEqual({ x: 20, y: 15 });
      for (let dy = -1; dy <= 1; dy += 1) {
        for (let dx = -1; dx <= 1; dx += 1) {
          expect(getTile(grid, start.x + dx, start.y + dy)).toBe(Tile.EMPTY);
        }
      }
    }
  });

  it('guarantees the minimum gold and mushrooms', () => {
    for (let seed = 0; seed < 20; seed += 1) {
      const { grid } = generateMap(seed);
      expect(countTiles(grid, Tile.GOLD)).toBeGreaterThanOrEqual(MAP.MIN_GOLD);
      expect(countTiles(grid, Tile.MUSHROOM)).toBeGreaterThanOrEqual(MAP.MIN_MUSHROOMS);
    }
  });

  it('roughly respects the empty/dirt/rock proportions', () => {
    const { grid } = generateMap(42);
    const interior = (grid.width - 2) * (grid.height - 2);
    const empty = countTiles(grid, Tile.EMPTY) + countTiles(grid, Tile.MUSHROOM);
    expect(empty / interior).toBeGreaterThan(MAP.EMPTY_FRACTION - 0.05);
    expect(empty / interior).toBeLessThan(MAP.EMPTY_FRACTION + 0.05);
  });
});

describe('tick rules', () => {
  const config: WorldConfig = { ...WORLD, START_ENERGY: 10, TICK_COST: 1, MUSHROOM_ENERGY: 5 };

  it('moving into an empty cell: costs only TICK_COST', () => {
    const world = createWorld(mapFromAscii(['#####', '#.@.#', '#####']), 1, config);
    const dwarf = world.dwarves[0]!;
    expect(applyAction(world, dwarf, 'RIGHT')).toBe('move');
    expect([dwarf.x, dwarf.y]).toEqual([3, 1]);
    expect(dwarf.energy).toBe(9);
    expect(dwarf.uniqueVisited).toBe(2);
  });

  it('digging: the dwarf stays in place, the cell becomes empty and it costs DIG_COST', () => {
    const world = createWorld(mapFromAscii(['#####', '#@dr#', '#####']), 1, config);
    const dwarf = world.dwarves[0]!;
    expect(applyAction(world, dwarf, 'RIGHT')).toBe('dig');
    expect([dwarf.x, dwarf.y]).toEqual([1, 1]);
    expect(getTile(world.grid, 2, 1)).toBe(Tile.EMPTY);
    expect(dwarf.energy).toBe(10 - 1 - config.DIG_COST.DIRT);
    expect(dwarf.idleTicks).toBe(0); // digging is not standing still
    expect(applyAction(world, dwarf, 'RIGHT')).toBe('move');
    expect(dwarf.x).toBe(2);
  });

  it('digging gold: +1 gold', () => {
    const world = createWorld(mapFromAscii(['####', '#@g#', '####']), 1, { ...config, START_ENERGY: 100 });
    const dwarf = world.dwarves[0]!;
    expect(applyAction(world, dwarf, 'RIGHT')).toBe('dig-gold');
    expect(dwarf.gold).toBe(1);
    expect(dwarf.energy).toBe(100 - 1 - config.DIG_COST.GOLD);
    expect(getTile(world.grid, 2, 1)).toBe(Tile.EMPTY);
  });

  it('mushroom: the dwarf steps in, gains energy and the mushroom disappears', () => {
    const world = createWorld(mapFromAscii(['####', '#@m#', '####']), 1, config);
    const dwarf = world.dwarves[0]!;
    expect(applyAction(world, dwarf, 'RIGHT')).toBe('eat');
    expect(dwarf.x).toBe(2);
    expect(dwarf.energy).toBe(10 + 5 - 1);
    expect(getTile(world.grid, 2, 1)).toBe(Tile.EMPTY);
  });

  it('bedrock and IDLE: no effect, they count as idle ticks', () => {
    const world = createWorld(mapFromAscii(['###', '#@#', '###']), 1, config);
    const dwarf = world.dwarves[0]!;
    expect(applyAction(world, dwarf, 'UP')).toBe('bump');
    expect(applyAction(world, dwarf, 'IDLE')).toBe('idle');
    expect([dwarf.x, dwarf.y]).toEqual([1, 1]);
    expect(dwarf.idleTicks).toBe(2);
    expect(dwarf.energy).toBe(8);
  });

  it('energy ≤ 0: the dwarf dies and no longer acts', () => {
    const world = createWorld(mapFromAscii(['#####', '#@rr#', '#####']), 1, config);
    const dwarf = world.dwarves[0]!;
    applyAction(world, dwarf, 'RIGHT'); // 10 - 1 - 6 = 3
    expect(dwarf.alive).toBe(true);
    applyAction(world, dwarf, 'RIGHT'); // moves: 2
    applyAction(world, dwarf, 'RIGHT'); // digs rock: 2 - 7 < 0
    expect(dwarf.alive).toBe(false);
    expect(dwarf.energy).toBe(0);
    expect(applyAction(world, dwarf, 'LEFT')).toBe('dead');
    expect(dwarf.x).toBe(2);
  });

  it('the evaluation ends at MAX_TICKS or when everyone dies', () => {
    const world = createWorld(mapFromAscii(['###', '#@#', '###']), 1, { ...config, START_ENERGY: 1000, MAX_TICKS: 3 });
    stepWorld(world, ['IDLE']);
    stepWorld(world, ['IDLE']);
    expect(isOver(world)).toBe(false);
    stepWorld(world, ['IDLE']);
    expect(isOver(world)).toBe(true);

    const short = createWorld(mapFromAscii(['###', '#@#', '###']), 1, { ...config, START_ENERGY: 1 });
    stepWorld(short, ['IDLE']);
    expect(isOver(short)).toBe(true);
  });

  it('createWorld copies the grid: the generated map stays untouched', () => {
    const map = mapFromAscii(['####', '#@d#', '####']);
    const world = createWorld(map, 1, config);
    applyAction(world, world.dwarves[0]!, 'RIGHT');
    expect(getTile(map.grid, 2, 1)).toBe(Tile.DIRT);
  });
});

describe('Deep scenario maps', () => {
  const deep = (seed: number) => generateMap(seed, DEEP_CONFIG.world, DEEP_CONFIG.map);

  it('the Classic scenario has no water and no unstable rock', () => {
    for (let seed = 0; seed < 10; seed += 1) {
      const { grid } = generateMap(seed);
      expect(countTiles(grid, Tile.WATER)).toBe(0);
      expect(countTiles(grid, Tile.UNSTABLE)).toBe(0);
    }
  });

  it('Deep has water pools and unstable rock, but the starting cave stays empty', () => {
    for (let seed = 0; seed < 10; seed += 1) {
      const { grid, start } = deep(seed);
      const interior = (grid.width - 2) * (grid.height - 2);
      expect(countTiles(grid, Tile.WATER)).toBe(Math.round(interior * DEEP_CONFIG.map.WATER_FRACTION));
      expect(countTiles(grid, Tile.UNSTABLE)).toBeGreaterThan(0);
      expect(getTile(grid, start.x, start.y)).toBe(Tile.EMPTY);
    }
  });

  it('part of the unstable rock sits next to the gold', () => {
    const { grid } = deep(3);
    let nearGold = 0;
    for (let y = 0; y < grid.height; y += 1) {
      for (let x = 0; x < grid.width; x += 1) {
        if (getTile(grid, x, y) !== Tile.UNSTABLE) continue;
        if ([[0, -1], [1, 0], [0, 1], [-1, 0]].some(([dx, dy]) => getTile(grid, x + dx!, y + dy!) === Tile.GOLD)) nearGold += 1;
      }
    }
    expect(nearGold).toBeGreaterThan(0);
  });
});

describe('phase 4 rules', () => {
  const config: WorldConfig = { ...WORLD, START_ENERGY: 100, TICK_COST: 1, WATER_COST: 2, DROWN_TICKS: 2, COLLAPSE_DELAY: 2, COLLAPSE_RADIUS: 1, GAS_COST: 3 };

  it('water: can be crossed at a higher cost', () => {
    const world = createWorld(mapFromAscii(['#####', '#@~.#', '#####']), 1, config);
    const dwarf = world.dwarves[0]!;
    expect(applyAction(world, dwarf, 'RIGHT')).toBe('swim');
    expect(dwarf.energy).toBe(100 - 1 - 2);
    expect(dwarf.waterTicks).toBe(1);
    applyAction(world, dwarf, 'RIGHT');
    expect(dwarf.waterTicks).toBe(0);
    expect(dwarf.alive).toBe(true);
  });

  it('water: beyond DROWN_TICKS consecutive ticks the dwarf drowns', () => {
    const world = createWorld(mapFromAscii(['######', '#@~~~#', '######']), 1, config);
    const dwarf = world.dwarves[0]!;
    applyAction(world, dwarf, 'RIGHT');
    applyAction(world, dwarf, 'RIGHT');
    expect(dwarf.alive).toBe(true);
    applyAction(world, dwarf, 'RIGHT');
    expect(dwarf.alive).toBe(false);
    expect(dwarf.deathCause).toBe('drowned');
  });

  it('unstable rock: after COLLAPSE_DELAY ticks it collapses, kills whoever stays and leaves rubble', () => {
    const world = createWorld(mapFromAscii(['#######', '#..@u.#', '#######']), 1, config);
    const dwarf = world.dwarves[0]!;
    stepWorld(world, ['RIGHT']); // digs the unstable rock at tick 0, collapse at the end of tick 2
    expect(getTile(world.grid, 4, 1)).toBe(Tile.EMPTY);
    expect(inCollapseZone(world, dwarf)).toBe(true);
    stepWorld(world, ['IDLE']);
    expect(dwarf.alive).toBe(true);
    stepWorld(world, ['IDLE']);
    expect(dwarf.alive).toBe(false);
    expect(dwarf.deathCause).toBe('collapse');
    expect(getTile(world.grid, 4, 1)).toBe(Tile.DIRT);
    expect(getTile(world.grid, 3, 1)).toBe(Tile.DIRT);
    expect(world.collapses).toHaveLength(1);
  });

  it('unstable rock: whoever gets away in time survives', () => {
    const world = createWorld(mapFromAscii(['#######', '#..@u.#', '#######']), 1, config);
    const dwarf = world.dwarves[0]!;
    stepWorld(world, ['RIGHT']);
    stepWorld(world, ['LEFT']);
    expect(inCollapseZone(world, dwarf)).toBe(false);
    stepWorld(world, ['LEFT']);
    expect(dwarf.alive).toBe(true);
    expect(world.pendingCollapses).toHaveLength(0);
    expect(getTile(world.grid, 3, 1)).toBe(Tile.DIRT); // the collapse filled the cell it started from
    expect(getTile(world.grid, 2, 1)).toBe(Tile.EMPTY); // outside the radius
  });

  it('several dwarves: gold dug by one is gone for the other, and the order rotates', () => {
    const map = mapFromAscii(['#####', '#.@g#', '#####']);
    const world = createWorld(map, 2, config);
    stepWorld(world, ['RIGHT', 'RIGHT']); // tick 0: dwarf 0 acts first
    expect(world.dwarves[0]!.gold).toBe(1);
    expect(world.dwarves[1]!.gold).toBe(0);
    expect(world.dwarves[1]!.x).toBe(3); // the cell was already empty: it moves

    const second = createWorld(map, 2, config);
    second.tick = 1; // at tick 1 dwarf 1 acts first
    stepWorld(second, ['RIGHT', 'RIGHT']);
    expect(second.dwarves[1]!.gold).toBe(1);
    expect(second.dwarves[0]!.gold).toBe(0);
  });
});
