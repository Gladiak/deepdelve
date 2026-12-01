/**
 * Vista della miniera su canvas (DESIGN.md §6.1).
 *
 * Disegna la griglia del nano selezionato (ogni nano scava la propria copia
 * della mappa) e sopra tutti i nani: il selezionato in evidenza, gli altri
 * come "fantasmi" semitrasparenti.
 */

import { nearestGold, NEIGHBORS, viewOffsets } from '../agent/sensors.ts';
import type { ViewMode } from '../config.ts';
import { getTile, type Grid, type Point } from '../world/grid.ts';
import { Tile } from '../world/tiles.ts';
import { pointerPosition, setupCanvas } from './canvas.ts';

export interface DwarfMarker {
  readonly x: number;
  readonly y: number;
  readonly alive: boolean;
  readonly selected: boolean;
  /** Nano di un'altra partita (un'altra copia della mappa): disegnato semitrasparente. */
  readonly ghost: boolean;
  /** Colore del cappuccio (per distinguere i nani nella stessa miniera). */
  readonly color?: string;
}

export interface MineOverlay {
  /** Celle visitate dal nano selezionato (scia). */
  readonly visited?: Uint8Array;
  /** Mostra cosa "sente" il nano in questa posizione: i vicini e l'oro nel raggio. */
  readonly senseFrom?: Point;
  readonly senseRadius?: number;
  /** Come vede il nano: celle della griglia o raggi (con la loro lunghezza). */
  readonly senseView?: ViewMode;
  readonly rayLength?: number;
  /** Crolli in arrivo: area e tick mancanti. */
  readonly collapses?: ReadonlyArray<{ readonly x: number; readonly y: number; readonly ticksLeft: number }>;
  readonly collapseRadius?: number;
}

// La miniera è una scena scura in entrambi i temi: colori fissi.
const TILE_COLORS: Record<Tile, string> = {
  [Tile.EMPTY]: '#2b211a',
  [Tile.DIRT]: '#7a5534',
  [Tile.ROCK]: '#6f6e78',
  [Tile.BEDROCK]: '#141118',
  [Tile.GOLD]: '#7a5534',
  [Tile.MUSHROOM]: '#2b211a',
  [Tile.WATER]: '#1f4f7a',
  [Tile.UNSTABLE]: '#6f6e78',
};

export class MineView {
  readonly cell: number;
  readonly width: number;
  readonly height: number;
  private readonly ctx: CanvasRenderingContext2D;
  private readonly canvas: HTMLCanvasElement;

  constructor(canvas: HTMLCanvasElement, cols: number, rows: number, cell = 16) {
    this.canvas = canvas;
    this.cell = cell;
    this.width = cols * cell;
    this.height = rows * cell;
    this.ctx = setupCanvas(canvas, this.width, this.height);
  }

  /** Cella sotto il puntatore. */
  cellAt(event: MouseEvent): Point {
    const p = pointerPosition(this.canvas, event, this.width, this.height);
    return { x: Math.floor(p.x / this.cell), y: Math.floor(p.y / this.cell) };
  }

  render(grid: Grid, markers: readonly DwarfMarker[], overlay: MineOverlay = {}): void {
    const { ctx, cell } = this;
    ctx.clearRect(0, 0, this.width, this.height);

    for (let y = 0; y < grid.height; y += 1) {
      for (let x = 0; x < grid.width; x += 1) {
        this.drawTile(getTile(grid, x, y), x * cell, y * cell, x, y);
      }
    }

    if (overlay.visited) {
      ctx.fillStyle = 'rgba(120, 200, 255, 0.10)';
      for (let i = 0; i < overlay.visited.length; i += 1) {
        if (overlay.visited[i]) {
          ctx.fillRect((i % grid.width) * cell, Math.floor(i / grid.width) * cell, cell, cell);
        }
      }
    }

    if (overlay.senseFrom) {
      this.drawSenses(grid, overlay.senseFrom, overlay.senseRadius ?? 0, overlay.senseView ?? 'grid3', overlay.rayLength ?? 8);
    }

    for (const c of overlay.collapses ?? []) {
      const r = overlay.collapseRadius ?? 1;
      ctx.fillStyle = 'rgba(240, 70, 50, 0.18)';
      ctx.fillRect((c.x - r) * cell, (c.y - r) * cell, (2 * r + 1) * cell, (2 * r + 1) * cell);
      ctx.strokeStyle = 'rgba(255, 90, 60, 0.95)';
      ctx.lineWidth = 2;
      ctx.setLineDash([4, 3]);
      ctx.strokeRect((c.x - r) * cell + 1, (c.y - r) * cell + 1, (2 * r + 1) * cell - 2, (2 * r + 1) * cell - 2);
      ctx.setLineDash([]);
      ctx.fillStyle = '#fff';
      ctx.font = 'bold 11px system-ui, sans-serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(String(c.ticksLeft), (c.x + 0.5) * cell, (c.y + 0.5) * cell);
    }

    // prima i fantasmi, poi gli altri, il selezionato sopra a tutti
    const rank = (m: DwarfMarker): number => (m.selected ? 2 : m.ghost ? 0 : 1);
    const ordered = [...markers].sort((a, b) => rank(a) - rank(b));
    for (const marker of ordered) {
      this.drawDwarf(marker);
    }
  }

  private drawTile(tile: Tile, px: number, py: number, x: number, y: number): void {
    const { ctx, cell } = this;
    ctx.fillStyle = TILE_COLORS[tile];
    ctx.fillRect(px, py, cell, cell);

    // piccola variazione deterministica per dare grana a terra e roccia
    if (tile === Tile.DIRT || tile === Tile.ROCK || tile === Tile.GOLD) {
      const h = ((x * 73856093) ^ (y * 19349663)) >>> 0;
      ctx.fillStyle = tile === Tile.ROCK ? 'rgba(255,255,255,0.07)' : 'rgba(0,0,0,0.12)';
      ctx.fillRect(px + (h % 9) + 2, py + ((h >> 4) % 9) + 2, 3, 2);
      ctx.fillRect(px + ((h >> 8) % 9) + 3, py + ((h >> 12) % 9) + 4, 2, 2);
    }
    if (tile === Tile.WATER) {
      ctx.strokeStyle = 'rgba(160, 210, 255, 0.45)';
      ctx.lineWidth = 1;
      const shift = (x + y) % 2 === 0 ? 0 : 3;
      ctx.beginPath();
      ctx.moveTo(px + 2, py + 6 + shift / 2);
      ctx.quadraticCurveTo(px + cell / 4 + 1, py + 3 + shift / 2, px + cell / 2, py + 6 + shift / 2);
      ctx.quadraticCurveTo(px + (3 * cell) / 4 - 1, py + 9 + shift / 2, px + cell - 2, py + 6 + shift / 2);
      ctx.stroke();
    }
    if (tile === Tile.UNSTABLE) {
      ctx.strokeStyle = '#2a1d18';
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(px + 3, py + 2);
      ctx.lineTo(px + 7, py + 7);
      ctx.lineTo(px + 5, py + 10);
      ctx.lineTo(px + 9, py + 14);
      ctx.moveTo(px + 7, py + 7);
      ctx.lineTo(px + 13, py + 5);
      ctx.stroke();
      ctx.fillStyle = 'rgba(230, 90, 40, 0.25)';
      ctx.fillRect(px, py, cell, cell);
    }
    if (tile === Tile.BEDROCK) {
      ctx.fillStyle = 'rgba(255,255,255,0.04)';
      ctx.fillRect(px, py, cell, 1);
    }
    if (tile === Tile.GOLD) {
      ctx.fillStyle = '#f4c430';
      ctx.beginPath();
      ctx.moveTo(px + cell / 2, py + 3);
      ctx.lineTo(px + cell - 3, py + cell / 2);
      ctx.lineTo(px + cell / 2, py + cell - 3);
      ctx.lineTo(px + 3, py + cell / 2);
      ctx.closePath();
      ctx.fill();
      ctx.fillStyle = '#fff6c8';
      ctx.fillRect(px + cell / 2 - 1, py + 5, 2, 2);
    }
    if (tile === Tile.MUSHROOM) {
      ctx.fillStyle = '#e8dcc4';
      ctx.fillRect(px + cell / 2 - 1.5, py + cell / 2, 3, cell / 2 - 3);
      ctx.fillStyle = '#d2483c';
      ctx.beginPath();
      ctx.arc(px + cell / 2, py + cell / 2 + 1, cell / 2 - 3, Math.PI, 0);
      ctx.fill();
      ctx.fillStyle = '#fff';
      ctx.fillRect(px + cell / 2 - 3, py + cell / 2 - 3, 2, 2);
    }
  }

  private drawSenses(grid: Grid, from: Point, radius: number, view: ViewMode, rayLength: number): void {
    const { ctx, cell } = this;
    ctx.strokeStyle = 'rgba(120, 220, 255, 0.55)';
    ctx.lineWidth = 1;
    if (view === 'rays') {
      ctx.strokeStyle = 'rgba(120, 220, 255, 0.4)';
      for (const n of NEIGHBORS) {
        ctx.beginPath();
        ctx.moveTo((from.x + 0.5) * cell, (from.y + 0.5) * cell);
        ctx.lineTo((from.x + 0.5 + n.dx * rayLength) * cell, (from.y + 0.5 + n.dy * rayLength) * cell);
        ctx.stroke();
      }
    } else {
      for (const n of viewOffsets(view)) {
        ctx.strokeRect((from.x + n.dx) * cell + 0.5, (from.y + n.dy) * cell + 0.5, cell - 1, cell - 1);
      }
    }
    if (radius > 0) {
      ctx.setLineDash([3, 3]);
      ctx.strokeStyle = 'rgba(244, 196, 48, 0.35)';
      ctx.strokeRect((from.x - radius) * cell + 0.5, (from.y - radius) * cell + 0.5, (2 * radius + 1) * cell - 1, (2 * radius + 1) * cell - 1);
      ctx.setLineDash([]);
      const gold = nearestGold(grid, from, radius);
      if (gold) {
        ctx.strokeStyle = 'rgba(244, 196, 48, 0.9)';
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo((from.x + 0.5) * cell, (from.y + 0.5) * cell);
        ctx.lineTo((gold.x + 0.5) * cell, (gold.y + 0.5) * cell);
        ctx.stroke();
      }
    }
  }

  private drawDwarf(marker: DwarfMarker): void {
    const { ctx, cell } = this;
    const cx = (marker.x + 0.5) * cell;
    const cy = (marker.y + 0.5) * cell;
    ctx.globalAlpha = marker.selected ? 1 : marker.ghost ? 0.35 : 0.9;

    if (!marker.alive) {
      ctx.strokeStyle = '#b8b0a8';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(cx - 4, cy - 4);
      ctx.lineTo(cx + 4, cy + 4);
      ctx.moveTo(cx + 4, cy - 4);
      ctx.lineTo(cx - 4, cy + 4);
      ctx.stroke();
      ctx.globalAlpha = 1;
      return;
    }

    // barba
    ctx.fillStyle = '#e9e2d6';
    ctx.beginPath();
    ctx.arc(cx, cy + 2, 5, 0, Math.PI * 2);
    ctx.fill();
    // cappuccio
    ctx.fillStyle = marker.color ?? (marker.selected ? '#3fb6e8' : '#c9a227');
    ctx.beginPath();
    ctx.moveTo(cx - 5, cy);
    ctx.lineTo(cx, cy - 7);
    ctx.lineTo(cx + 5, cy);
    ctx.closePath();
    ctx.fill();
    // occhi
    ctx.fillStyle = '#1a1410';
    ctx.fillRect(cx - 2.5, cy, 1.5, 1.5);
    ctx.fillRect(cx + 1, cy, 1.5, 1.5);

    if (marker.selected) {
      ctx.strokeStyle = '#7fe3ff';
      ctx.lineWidth = 1.5;
      ctx.strokeRect(marker.x * cell + 0.75, marker.y * cell + 0.75, cell - 1.5, cell - 1.5);
    }
    ctx.globalAlpha = 1;
  }
}
