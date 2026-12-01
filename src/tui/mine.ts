/**
 * The mine in the terminal, with the nodeDwarves charset (code page 437).
 *
 * As in nodeDwarves, no background colors and no solid blocks: only light
 * colored characters on the terminal's background. Dug tunnels stay empty
 * ("negative" space); dirt and rock have a texture that changes from cell to
 * cell, so they read as matter without feeling heavy:
 *
 *   ☻  dwarf           φ  mushroom         ♦  gold
 *   .,  dirt           #  rock             ▒  bedrock
 *   ≈  water           %  unstable rock    x  dead dwarf
 *   ▼  ladder (next level)                 ~  gas
 *   ·  trail of the selected dwarf (light blue) and direction of the gold it senses (golden)
 *   3  collapse coming in 3 ticks (in red, over the whole area)
 *
 * Every cell is 2 characters wide (terminal cells are twice as tall as they
 * are wide: this way the map does not come out squashed); with a narrow
 * terminal it drops to 1 character.
 */

import type { Point } from '../world/grid.ts';
import { getTile, type Grid } from '../world/grid.ts';
import { Tile } from '../world/tiles.ts';
import type { Rgb, Screen } from './screen.ts';

interface TileLook {
  /** Variants of the 1-wide cell: picked by position, so solid masses get a texture. */
  readonly glyphs: readonly string[];
  /** Variants of the 2-wide cell. */
  readonly wide: readonly string[];
  readonly fg: Rgb;
  readonly bold?: boolean;
}

export const TILE_LOOK: Readonly<Record<Tile, TileLook>> = {
  [Tile.EMPTY]: { glyphs: [' '], wide: ['  '], fg: [0, 0, 0] },
  // dirt: a sparse texture of commas and apostrophes, like the nodeDwarves meadows
  [Tile.DIRT]: { glyphs: [',', "'", '.', ':'], wide: ['.,', ',.', "'.", ".'", ",'", "',", ':.', '.:'], fg: [140, 98, 62] },
  // rock: the roguelike wall
  [Tile.ROCK]: { glyphs: ['#'], wide: ['##'], fg: [112, 112, 124] },
  [Tile.BEDROCK]: { glyphs: ['▒'], wide: ['▒▒'], fg: [52, 48, 58] },
  [Tile.GOLD]: { glyphs: ['♦'], wide: ['♦ '], fg: [255, 206, 60], bold: true },
  [Tile.MUSHROOM]: { glyphs: ['φ'], wide: ['φ '], fg: [255, 96, 104], bold: true },
  [Tile.WATER]: { glyphs: ['≈'], wide: ['≈≈'], fg: [72, 156, 255] },
  // unstable rock: rock that crumbles
  [Tile.UNSTABLE]: { glyphs: ['%'], wide: ['% ', ' %'], fg: [236, 120, 56], bold: true },
  // infinite mine: the ladder down and the gas (invisible to dwarves without a canary)
  [Tile.LADDER]: { glyphs: ['▼'], wide: ['▼▼'], fg: [120, 255, 170], bold: true },
  [Tile.GAS]: { glyphs: ['~'], wide: ['~ ', ' ~'], fg: [128, 176, 72] },
};

/** Stable variant for a cell (does not change from one frame to the next). */
function variant<T>(options: readonly T[], x: number, y: number): T {
  return options[options.length === 1 ? 0 : (((x * 374761393) ^ (y * 668265263)) >>> 0) % 7919 % options.length]!;
}

/** Dwarf colors: the selected one and the others in the same mine. */
export const DWARF_COLORS: readonly Rgb[] = [
  [80, 230, 255],
  [255, 236, 110],
  [255, 140, 70],
  [150, 240, 110],
  [225, 120, 255],
];

const TRAIL: Rgb = [70, 120, 160];
const GOLD_HINT: Rgb = [170, 138, 50];
const DANGER: Rgb = [255, 64, 48];

export interface MineDwarf {
  readonly x: number;
  readonly y: number;
  readonly alive: boolean;
  readonly selected: boolean;
  /** Dwarf from another copy of the map: drawn in gray. */
  readonly ghost: boolean;
  readonly color: Rgb;
}

export interface MineOverlay {
  readonly visited?: Uint8Array;
  readonly gold?: Point | null;
  readonly from?: Point;
  readonly collapses?: ReadonlyArray<{ readonly x: number; readonly y: number; readonly ticksLeft: number }>;
  readonly collapseRadius?: number;
  /** A cell to show as another (the ladder not yet found is drawn as the ground). */
  readonly disguise?: { readonly x: number; readonly y: number; readonly as: Tile };
  /** Darkness (infinite mine): cells beyond `radius` from the point are drawn dark. */
  readonly fog?: { readonly center: Point; readonly radius: number };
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
        const index = (c.y + dy) * grid.width + c.x + dx;
        danger.set(index, Math.min(danger.get(index) ?? Infinity, c.ticksLeft));
      }
    }
  }
  const goldLine = overlay.gold && overlay.from ? lineCells(overlay.from, overlay.gold, grid.width) : new Set<number>();

  for (let y = 0; y < grid.height; y += 1) {
    for (let x = 0; x < grid.width; x += 1) {
      const index = y * grid.width + x;
      const real = getTile(grid, x, y);
      const tile = overlay.disguise && overlay.disguise.x === x && overlay.disguise.y === y && real === Tile.LADDER ? overlay.disguise.as : real;
      const look = TILE_LOOK[tile];
      let text = variant(cellWidth === 2 ? look.wide : look.glyphs, x, y);
      let fg = look.fg;
      let bold = look.bold ?? false;

      const ticksLeft = danger.get(index);
      if (ticksLeft !== undefined) {
        // collapse area: everything in red, the countdown in the empty cells
        fg = DANGER;
        bold = true;
        if (tile === Tile.EMPTY || tile === Tile.MUSHROOM) text = cellWidth === 2 ? ` ${ticksLeft}` : String(ticksLeft);
      } else if (tile === Tile.EMPTY) {
        if (goldLine.has(index)) {
          text = cellWidth === 2 ? ' ·' : '·';
          fg = GOLD_HINT;
        } else if (overlay.visited?.[index]) {
          text = cellWidth === 2 ? ' ·' : '·';
          fg = TRAIL;
        }
      }
      const fog = overlay.fog;
      if (fog && Math.max(Math.abs(x - fog.center.x), Math.abs(y - fog.center.y)) > fog.radius && tile !== Tile.BEDROCK) {
        fg = [Math.round(fg[0] * 0.3), Math.round(fg[1] * 0.3), Math.round(fg[2] * 0.3)];
        bold = false;
      }
      screen.text(left + x * cellWidth, top + y, text, { fg, bg: null, bold });
    }
  }

  // ghosts first, then the others, the selected one on top of everything
  const rank = (d: MineDwarf): number => (d.selected ? 2 : d.ghost ? 0 : 1);
  for (const d of [...dwarves].sort((a, b) => rank(a) - rank(b))) {
    // ghosts never cover this mine's terrain
    if (d.ghost && getTile(grid, d.x, d.y) !== Tile.EMPTY) continue;
    const fg: Rgb = !d.alive ? [150, 140, 130] : d.ghost ? [110, 104, 98] : d.color;
    const glyph = d.alive ? '☻' : 'x';
    // the selected one has an "arrow" next to it, so it is easy to spot
    const text = cellWidth === 2 ? (d.selected && d.alive ? `${glyph}◄` : `${glyph} `) : glyph;
    screen.text(left + d.x * cellWidth, top + d.y, text, { fg, bg: null, bold: !d.ghost });
  }
}

/** Cells on the line between two points (Bresenham), endpoints excluded. */
function lineCells(from: Point, to: Point, width: number): Set<number> {
  const cells = new Set<number>();
  let { x, y } = from;
  const dx = Math.abs(to.x - x);
  const dy = -Math.abs(to.y - y);
  const sx = x < to.x ? 1 : -1;
  const sy = y < to.y ? 1 : -1;
  let err = dx + dy;
  while (x !== to.x || y !== to.y) {
    const e2 = 2 * err;
    if (e2 >= dy) {
      err += dy;
      x += sx;
    }
    if (e2 <= dx) {
      err += dx;
      y += sy;
    }
    if (x !== to.x || y !== to.y) cells.add(y * width + x);
  }
  return cells;
}
