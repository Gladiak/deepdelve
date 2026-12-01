/**
 * La miniera nel terminale, con il charset di nodeDwarves (code page 437):
 *
 *   ☻  nano (come i nani di nodeDwarves)     ·  galleria vuota
 *   ░  terra      ▓  roccia      █  bedrock   ▒  roccia instabile
 *   ♦  oro        φ  fungo (il cibo di nodeDwarves)   ≈  acqua
 *   x  nano morto (come i danni d'assedio)
 *
 * Ogni cella è larga 2 caratteri (le celle del terminale sono alte il
 * doppio di quanto sono larghe: così la mappa non esce schiacciata); con un
 * terminale stretto si passa a 1 carattere.
 */

import type { Point } from '../world/grid.ts';
import { getTile, type Grid } from '../world/grid.ts';
import { Tile } from '../world/tiles.ts';
import type { Rgb, Screen } from './screen.ts';

interface TileLook {
  readonly glyph: string;
  readonly fg: Rgb;
  readonly bg: Rgb;
}

const FLOOR: Rgb = [38, 30, 24];
const DIRT_BG: Rgb = [78, 54, 34];

export const TILE_LOOK: Readonly<Record<Tile, TileLook>> = {
  [Tile.EMPTY]: { glyph: '·', fg: [92, 76, 62], bg: FLOOR },
  [Tile.DIRT]: { glyph: '░', fg: [150, 108, 68], bg: DIRT_BG },
  [Tile.ROCK]: { glyph: '▓', fg: [150, 142, 134], bg: [72, 70, 76] },
  [Tile.BEDROCK]: { glyph: '█', fg: [28, 24, 32], bg: [20, 17, 23] },
  [Tile.GOLD]: { glyph: '♦', fg: [244, 196, 48], bg: DIRT_BG },
  [Tile.MUSHROOM]: { glyph: 'φ', fg: [226, 84, 70], bg: FLOOR },
  [Tile.WATER]: { glyph: '≈', fg: [130, 190, 245], bg: [28, 70, 118] },
  [Tile.UNSTABLE]: { glyph: '▒', fg: [230, 120, 70], bg: [86, 62, 60] },
};

/** Colori dei cappucci: il nano selezionato e gli altri nella stessa miniera. */
export const DWARF_COLORS: readonly Rgb[] = [
  [96, 210, 255],
  [255, 214, 90],
  [240, 132, 74],
  [155, 232, 106],
  [211, 107, 232],
];

export interface MineDwarf {
  readonly x: number;
  readonly y: number;
  readonly alive: boolean;
  readonly selected: boolean;
  /** Nano di un'altra copia della mappa: disegnato in grigio. */
  readonly ghost: boolean;
  readonly color: Rgb;
}

export interface MineOverlay {
  readonly visited?: Uint8Array;
  readonly gold?: Point | null;
  readonly from?: Point;
  readonly collapses?: ReadonlyArray<{ readonly x: number; readonly y: number; readonly ticksLeft: number }>;
  readonly collapseRadius?: number;
}

export function drawMine(
  screen: Screen,
  left: number,
  top: number,
  grid: Grid,
  dwarves: readonly MineDwarf[],
  overlay: MineOverlay,
  cellWidth: 1 | 2,
): void {
  const danger = new Map<number, number>();
  for (const c of overlay.collapses ?? []) {
    const r = overlay.collapseRadius ?? 1;
    for (let dy = -r; dy <= r; dy += 1) {
      for (let dx = -r; dx <= r; dx += 1) {
        danger.set((c.y + dy) * grid.width + c.x + dx, c.ticksLeft);
      }
    }
  }
  const goldLine = new Set<number>();
  if (overlay.gold && overlay.from) {
    // celle sulla linea tra il nano e l'oro che sente (Bresenham)
    let { x, y } = overlay.from;
    const { x: x1, y: y1 } = overlay.gold;
    const dx = Math.abs(x1 - x);
    const dy = -Math.abs(y1 - y);
    const sx = x < x1 ? 1 : -1;
    const sy = y < y1 ? 1 : -1;
    let err = dx + dy;
    while (x !== x1 || y !== y1) {
      const e2 = 2 * err;
      if (e2 >= dy) {
        err += dy;
        x += sx;
      }
      if (e2 <= dx) {
        err += dx;
        y += sy;
      }
      if (x !== x1 || y !== y1) goldLine.add(y * grid.width + x);
    }
  }

  for (let y = 0; y < grid.height; y += 1) {
    for (let x = 0; x < grid.width; x += 1) {
      const index = y * grid.width + x;
      const tile = getTile(grid, x, y);
      const look = TILE_LOOK[tile];
      let bg = look.bg;
      if (overlay.visited?.[index] && tile === Tile.EMPTY) bg = [34, 46, 58];
      if (goldLine.has(index)) bg = blend(bg, [244, 196, 48], 0.25);
      const ticksLeft = danger.get(index);
      if (ticksLeft !== undefined) bg = [150, 40, 30];
      const glyph = cellWidth === 2 ? (tile === Tile.EMPTY || tile === Tile.GOLD || tile === Tile.MUSHROOM ? ` ${look.glyph}` : look.glyph.repeat(2)) : look.glyph;
      const shown = ticksLeft !== undefined && cellWidth === 2 && tile === Tile.EMPTY ? ` ${ticksLeft}` : glyph;
      screen.text(left + x * cellWidth, top + y, shown, { fg: ticksLeft !== undefined ? [255, 230, 220] : look.fg, bg });
    }
  }

  // prima i fantasmi, poi gli altri, il selezionato sopra a tutti
  const rank = (d: MineDwarf): number => (d.selected ? 2 : d.ghost ? 0 : 1);
  for (const d of [...dwarves].sort((a, b) => rank(a) - rank(b))) {
    const tile = getTile(grid, d.x, d.y);
    const bg = d.selected ? [20, 70, 90] as Rgb : TILE_LOOK[tile].bg;
    const fg: Rgb = !d.alive ? [150, 140, 130] : d.ghost ? [120, 112, 104] : d.color;
    const glyph = d.alive ? '☻' : 'x';
    screen.text(left + d.x * cellWidth, top + d.y, cellWidth === 2 ? `${glyph} ` : glyph, { fg, bg, bold: d.selected });
  }
}

function blend(a: Rgb, b: Rgb, t: number): Rgb {
  return [0, 1, 2].map((i) => Math.round(a[i]! + (b[i]! - a[i]!) * t)) as unknown as Rgb;
}
