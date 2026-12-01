/**
 * Generazione procedurale della miniera (DESIGN.md §3.4).
 *
 * Stesso seed → stessa mappa. Ogni generazione dell'evoluzione usa mappe
 * nuove, così i nani imparano a scavare e non a memorizzare un percorso.
 *
 * Passi:
 *   1. bordo di bedrock
 *   2. value noise su ogni cella interna; le celle vengono ordinate per valore
 *      e divise per quantili: le più basse diventano gallerie vuote, le più
 *      alte roccia, le altre terra. Così la composizione è sempre la stessa
 *      (es. 30% vuoto) anche se il noise cambia da seed a seed
 *   3. caverna vuota di partenza al centro
 *   4. oro sparso nelle celle solide, funghi nelle gallerie
 *   (fase 4, solo se configurati) pozze d'acqua prima dell'oro, roccia
 *   instabile alla fine, in buona parte accanto all'oro
 */

import { MAP, WORLD, type MapConfig, type WorldConfig } from '../config.ts';
import { deriveSeed, Rng } from '../rng.ts';
import { createGrid, getTile, setTile, type Grid, type Point } from './grid.ts';
import { fractalNoise } from './noise.ts';
import { Tile } from './tiles.ts';

export interface GeneratedMap {
  readonly seed: number;
  readonly grid: Grid;
  readonly start: Point;
}

export function generateMap(seed: number, world: WorldConfig = WORLD, map: MapConfig = MAP): GeneratedMap {
  const rng = new Rng(seed);
  const { WIDTH: width, HEIGHT: height } = world;
  const grid = createGrid(width, height, Tile.BEDROCK);
  const start: Point = { x: Math.floor(width / 2), y: Math.floor(height / 2) };

  // 1-2. interno: noise → vuoto / terra / roccia per quantili
  const noiseSeed = rng.int(0, 0x7fffffff);
  const interior: Array<{ x: number; y: number; n: number }> = [];
  for (let y = 1; y < height - 1; y += 1) {
    for (let x = 1; x < width - 1; x += 1) {
      const n = fractalNoise(x * map.NOISE_SCALE, y * map.NOISE_SCALE, noiseSeed, map.NOISE_OCTAVES);
      interior.push({ x, y, n });
    }
  }
  const sorted = [...interior].sort((a, b) => a.n - b.n);
  const emptyCount = Math.round(sorted.length * map.EMPTY_FRACTION);
  const rockCount = Math.round(sorted.length * map.ROCK_FRACTION);
  sorted.forEach((cell, rank) => {
    let tile: Tile = Tile.DIRT;
    if (rank < emptyCount) {
      tile = Tile.EMPTY;
    } else if (rank >= sorted.length - rockCount) {
      tile = Tile.ROCK;
    }
    setTile(grid, cell.x, cell.y, tile);
  });

  // 3. caverna di partenza
  const half = Math.floor(map.START_CAVE / 2);
  const inCave = (x: number, y: number): boolean =>
    Math.abs(x - start.x) <= half && Math.abs(y - start.y) <= half;
  for (let dy = -half; dy <= half; dy += 1) {
    for (let dx = -half; dx <= half; dx += 1) {
      setTile(grid, start.x + dx, start.y + dy, Tile.EMPTY);
    }
  }

  // 3b. pozze d'acqua (fase 4): un secondo campo di noise, le celle più basse diventano acqua.
  // Usa seed derivati e non `rng`, così le mappe dello scenario classico restano identiche.
  if (map.WATER_FRACTION > 0) {
    const waterSeed = deriveSeed(seed, 'water') & 0x7fffffff;
    const candidates = interior
      .filter(({ x, y }) => !inCave(x, y))
      .map(({ x, y }) => ({ x, y, n: fractalNoise(x * map.NOISE_SCALE * 1.4, y * map.NOISE_SCALE * 1.4, waterSeed, 2) }))
      .sort((a, b) => a.n - b.n);
    const waterCount = Math.round(interior.length * map.WATER_FRACTION);
    for (const cell of candidates.slice(0, waterCount)) {
      setTile(grid, cell.x, cell.y, Tile.WATER);
    }
  }

  // 4. oro nelle celle solide (fuori dalla caverna)
  const goldTarget = Math.max(map.MIN_GOLD, Math.round(interior.length * map.GOLD_DENSITY));
  const solid = interior.filter(({ x, y }) => {
    const t = getTile(grid, x, y);
    return (t === Tile.DIRT || t === Tile.ROCK) && !inCave(x, y);
  });
  for (const cell of rng.shuffle(solid).slice(0, goldTarget)) {
    setTile(grid, cell.x, cell.y, Tile.GOLD);
  }

  // 4. funghi nelle gallerie (fuori dalla caverna); se le gallerie non bastano, anche nella terra
  const mushroomTarget = Math.max(map.MIN_MUSHROOMS, Math.round(interior.length * map.MUSHROOM_DENSITY));
  const empty = rng.shuffle(interior.filter(({ x, y }) => getTile(grid, x, y) === Tile.EMPTY && !inCave(x, y)));
  const dirt = rng.shuffle(interior.filter(({ x, y }) => getTile(grid, x, y) === Tile.DIRT && !inCave(x, y)));
  for (const cell of [...empty, ...dirt].slice(0, mushroomTarget)) {
    setTile(grid, cell.x, cell.y, Tile.MUSHROOM);
  }

  // 5. roccia instabile (fase 4): spesso accanto all'oro, il rischio sta vicino al premio
  if (map.UNSTABLE_FRACTION > 0 || map.UNSTABLE_NEAR_GOLD > 0) {
    const hazardRng = new Rng(deriveSeed(seed, 'unstable'));
    const isSolid = (x: number, y: number): boolean => {
      const t = getTile(grid, x, y);
      return (t === Tile.DIRT || t === Tile.ROCK) && !inCave(x, y);
    };
    for (const { x, y } of interior) {
      if (getTile(grid, x, y) !== Tile.GOLD) {
        continue;
      }
      for (const [dx, dy] of [[0, -1], [1, 0], [0, 1], [-1, 0]] as const) {
        if (isSolid(x + dx, y + dy) && hazardRng.chance(map.UNSTABLE_NEAR_GOLD)) {
          setTile(grid, x + dx, y + dy, Tile.UNSTABLE);
        }
      }
    }
    const solidLeft = hazardRng.shuffle(interior.filter(({ x, y }) => isSolid(x, y)));
    for (const cell of solidLeft.slice(0, Math.round(interior.length * map.UNSTABLE_FRACTION))) {
      setTile(grid, cell.x, cell.y, Tile.UNSTABLE);
    }
  }

  return { seed, grid, start };
}
