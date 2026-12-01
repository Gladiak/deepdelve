import { describe, expect, it } from 'vitest';
import { DEEP_CONFIG, MAP, WORLD, type WorldConfig } from '../src/config.ts';
import { countTiles, getTile } from '../src/world/grid.ts';
import { generateMap } from '../src/world/mapgen.ts';
import { Tile } from '../src/world/tiles.ts';
import { applyAction, createWorld, inCollapseZone, isOver, stepWorld } from '../src/world/world.ts';
import { mapFromAscii } from './helpers.ts';

describe('mapgen', () => {
  it('stesso seed → stessa mappa, seed diverso → mappa diversa', () => {
    expect(generateMap(7).grid.cells).toEqual(generateMap(7).grid.cells);
    expect(generateMap(7).grid.cells).not.toEqual(generateMap(8).grid.cells);
  });

  it('ha le dimensioni configurate e il bordo di bedrock', () => {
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
    // nessun bedrock all'interno
    expect(countTiles(grid, Tile.BEDROCK)).toBe(2 * grid.width + 2 * (grid.height - 2));
  });

  it('la partenza è al centro, in una caverna vuota 3×3', () => {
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

  it('garantisce il minimo di oro e funghi', () => {
    for (let seed = 0; seed < 20; seed += 1) {
      const { grid } = generateMap(seed);
      expect(countTiles(grid, Tile.GOLD)).toBeGreaterThanOrEqual(MAP.MIN_GOLD);
      expect(countTiles(grid, Tile.MUSHROOM)).toBeGreaterThanOrEqual(MAP.MIN_MUSHROOMS);
    }
  });

  it('rispetta circa le proporzioni vuoto/terra/roccia', () => {
    const { grid } = generateMap(42);
    const interior = (grid.width - 2) * (grid.height - 2);
    const empty = countTiles(grid, Tile.EMPTY) + countTiles(grid, Tile.MUSHROOM);
    expect(empty / interior).toBeGreaterThan(MAP.EMPTY_FRACTION - 0.05);
    expect(empty / interior).toBeLessThan(MAP.EMPTY_FRACTION + 0.05);
  });
});

describe('regole del tick', () => {
  const config: WorldConfig = { ...WORLD, START_ENERGY: 10, TICK_COST: 1, MUSHROOM_ENERGY: 5 };

  it('movimento in una cella vuota: costa solo TICK_COST', () => {
    const world = createWorld(mapFromAscii(['#####', '#.@.#', '#####']), 1, config);
    const dwarf = world.dwarves[0]!;
    expect(applyAction(world, dwarf, 'RIGHT')).toBe('move');
    expect([dwarf.x, dwarf.y]).toEqual([3, 1]);
    expect(dwarf.energy).toBe(9);
    expect(dwarf.uniqueVisited).toBe(2);
  });

  it('scavare: il nano resta fermo, la cella diventa vuota e costa il DIG_COST', () => {
    const world = createWorld(mapFromAscii(['#####', '#@dr#', '#####']), 1, config);
    const dwarf = world.dwarves[0]!;
    expect(applyAction(world, dwarf, 'RIGHT')).toBe('dig');
    expect([dwarf.x, dwarf.y]).toEqual([1, 1]);
    expect(getTile(world.grid, 2, 1)).toBe(Tile.EMPTY);
    expect(dwarf.energy).toBe(10 - 1 - config.DIG_COST.DIRT);
    expect(dwarf.idleTicks).toBe(0); // scavare non è stare fermi
    expect(applyAction(world, dwarf, 'RIGHT')).toBe('move');
    expect(dwarf.x).toBe(2);
  });

  it('scavare l\'oro: +1 oro', () => {
    const world = createWorld(mapFromAscii(['####', '#@g#', '####']), 1, { ...config, START_ENERGY: 100 });
    const dwarf = world.dwarves[0]!;
    expect(applyAction(world, dwarf, 'RIGHT')).toBe('dig-gold');
    expect(dwarf.gold).toBe(1);
    expect(dwarf.energy).toBe(100 - 1 - config.DIG_COST.GOLD);
    expect(getTile(world.grid, 2, 1)).toBe(Tile.EMPTY);
  });

  it('fungo: il nano ci entra, guadagna energia e il fungo sparisce', () => {
    const world = createWorld(mapFromAscii(['####', '#@m#', '####']), 1, config);
    const dwarf = world.dwarves[0]!;
    expect(applyAction(world, dwarf, 'RIGHT')).toBe('eat');
    expect(dwarf.x).toBe(2);
    expect(dwarf.energy).toBe(10 + 5 - 1);
    expect(getTile(world.grid, 2, 1)).toBe(Tile.EMPTY);
  });

  it('bedrock e IDLE: nessun effetto, contano come tick fermi', () => {
    const world = createWorld(mapFromAscii(['###', '#@#', '###']), 1, config);
    const dwarf = world.dwarves[0]!;
    expect(applyAction(world, dwarf, 'UP')).toBe('bump');
    expect(applyAction(world, dwarf, 'IDLE')).toBe('idle');
    expect([dwarf.x, dwarf.y]).toEqual([1, 1]);
    expect(dwarf.idleTicks).toBe(2);
    expect(dwarf.energy).toBe(8);
  });

  it('energia ≤ 0: il nano muore e non agisce più', () => {
    const world = createWorld(mapFromAscii(['#####', '#@rr#', '#####']), 1, config);
    const dwarf = world.dwarves[0]!;
    applyAction(world, dwarf, 'RIGHT'); // 10 - 1 - 6 = 3
    expect(dwarf.alive).toBe(true);
    applyAction(world, dwarf, 'RIGHT'); // muove: 2
    applyAction(world, dwarf, 'RIGHT'); // scava roccia: 2 - 7 < 0
    expect(dwarf.alive).toBe(false);
    expect(dwarf.energy).toBe(0);
    expect(applyAction(world, dwarf, 'LEFT')).toBe('dead');
    expect(dwarf.x).toBe(2);
  });

  it('la valutazione termina a MAX_TICKS o quando muoiono tutti', () => {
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

  it('createWorld copia la griglia: la mappa generata resta intatta', () => {
    const map = mapFromAscii(['####', '#@d#', '####']);
    const world = createWorld(map, 1, config);
    applyAction(world, world.dwarves[0]!, 'RIGHT');
    expect(getTile(map.grid, 2, 1)).toBe(Tile.DIRT);
  });
});

describe('mappe dello scenario profondo', () => {
  const deep = (seed: number) => generateMap(seed, DEEP_CONFIG.world, DEEP_CONFIG.map);

  it('lo scenario classico non ha acqua né roccia instabile', () => {
    for (let seed = 0; seed < 10; seed += 1) {
      const { grid } = generateMap(seed);
      expect(countTiles(grid, Tile.WATER)).toBe(0);
      expect(countTiles(grid, Tile.UNSTABLE)).toBe(0);
    }
  });

  it('il profondo ha pozze d\'acqua e roccia instabile, ma la caverna di partenza resta vuota', () => {
    for (let seed = 0; seed < 10; seed += 1) {
      const { grid, start } = deep(seed);
      const interior = (grid.width - 2) * (grid.height - 2);
      expect(countTiles(grid, Tile.WATER)).toBe(Math.round(interior * DEEP_CONFIG.map.WATER_FRACTION));
      expect(countTiles(grid, Tile.UNSTABLE)).toBeGreaterThan(0);
      expect(getTile(grid, start.x, start.y)).toBe(Tile.EMPTY);
    }
  });

  it('una parte della roccia instabile sta accanto all\'oro', () => {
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

describe('regole della fase 4', () => {
  const config: WorldConfig = { ...WORLD, START_ENERGY: 100, TICK_COST: 1, WATER_COST: 2, DROWN_TICKS: 2, COLLAPSE_DELAY: 2, COLLAPSE_RADIUS: 1 };

  it('acqua: si attraversa pagando di più', () => {
    const world = createWorld(mapFromAscii(['#####', '#@~.#', '#####']), 1, config);
    const dwarf = world.dwarves[0]!;
    expect(applyAction(world, dwarf, 'RIGHT')).toBe('swim');
    expect(dwarf.energy).toBe(100 - 1 - 2);
    expect(dwarf.waterTicks).toBe(1);
    applyAction(world, dwarf, 'RIGHT');
    expect(dwarf.waterTicks).toBe(0);
    expect(dwarf.alive).toBe(true);
  });

  it('acqua: oltre DROWN_TICKS tick consecutivi si annega', () => {
    const world = createWorld(mapFromAscii(['######', '#@~~~#', '######']), 1, config);
    const dwarf = world.dwarves[0]!;
    applyAction(world, dwarf, 'RIGHT');
    applyAction(world, dwarf, 'RIGHT');
    expect(dwarf.alive).toBe(true);
    applyAction(world, dwarf, 'RIGHT');
    expect(dwarf.alive).toBe(false);
    expect(dwarf.deathCause).toBe('annegato');
  });

  it('roccia instabile: dopo COLLAPSE_DELAY tick crolla, uccide chi resta e lascia detriti', () => {
    const world = createWorld(mapFromAscii(['#######', '#..@u.#', '#######']), 1, config);
    const dwarf = world.dwarves[0]!;
    stepWorld(world, ['RIGHT']); // scava l'instabile al tick 0, crollo alla fine del tick 2
    expect(getTile(world.grid, 4, 1)).toBe(Tile.EMPTY);
    expect(inCollapseZone(world, dwarf)).toBe(true);
    stepWorld(world, ['IDLE']);
    expect(dwarf.alive).toBe(true);
    stepWorld(world, ['IDLE']);
    expect(dwarf.alive).toBe(false);
    expect(dwarf.deathCause).toBe('crollo');
    expect(getTile(world.grid, 4, 1)).toBe(Tile.DIRT);
    expect(getTile(world.grid, 3, 1)).toBe(Tile.DIRT);
    expect(world.collapses).toHaveLength(1);
  });

  it('roccia instabile: chi si allontana in tempo si salva', () => {
    const world = createWorld(mapFromAscii(['#######', '#..@u.#', '#######']), 1, config);
    const dwarf = world.dwarves[0]!;
    stepWorld(world, ['RIGHT']);
    stepWorld(world, ['LEFT']);
    expect(inCollapseZone(world, dwarf)).toBe(false);
    stepWorld(world, ['LEFT']);
    expect(dwarf.alive).toBe(true);
    expect(world.pendingCollapses).toHaveLength(0);
    expect(getTile(world.grid, 3, 1)).toBe(Tile.DIRT); // il crollo ha riempito la cella da cui è partito
    expect(getTile(world.grid, 2, 1)).toBe(Tile.EMPTY); // fuori dal raggio
  });

  it('più nani: l\'oro scavato da uno non c\'è più per l\'altro, e l\'ordine ruota', () => {
    const map = mapFromAscii(['#####', '#.@g#', '#####']);
    const world = createWorld(map, 2, config);
    stepWorld(world, ['RIGHT', 'RIGHT']); // tick 0: agisce prima il nano 0
    expect(world.dwarves[0]!.gold).toBe(1);
    expect(world.dwarves[1]!.gold).toBe(0);
    expect(world.dwarves[1]!.x).toBe(3); // la cella era già vuota: si sposta

    const second = createWorld(map, 2, config);
    second.tick = 1; // al tick 1 agisce prima il nano 1
    stepWorld(second, ['RIGHT', 'RIGHT']);
    expect(second.dwarves[1]!.gold).toBe(1);
    expect(second.dwarves[0]!.gold).toBe(0);
  });
});
