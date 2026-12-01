/**
 * Vista della miniera su canvas (DESIGN.md §6.1).
 *
 * Disegna la griglia del nano selezionato (ogni nano scava la propria copia
 * della mappa) e sopra tutti i nani: il selezionato in evidenza, gli altri
 * come "fantasmi" semitrasparenti.
 */

import { nearestGold, NEIGHBORS } from '../agent/sensors.ts';
import { getTile, type Grid, type Point } from '../world/grid.ts';
import { Tile } from '../world/tiles.ts';
import { pointerPosition, setupCanvas } from './canvas.ts';

export interface DwarfMarker {
  readonly x: number;
  readonly y: number;
  readonly alive: boolean;
  readonly selected: boolean;
}

export interface MineOverlay {
  /** Celle visitate dal nano selezionato (scia). */
  readonly visited?: Uint8Array;
  /** Mostra cosa "sente" il nano in questa posizione: i vicini e l'oro nel raggio. */
  readonly senseFrom?: Point;
  readonly senseRadius?: number;
}

// La miniera è una scena scura in entrambi i temi: colori fissi.
const TILE_COLORS: Record<Tile, string> = {
  [Tile.EMPTY]: '#2b211a',
  [Tile.DIRT]: '#7a5534',
  [Tile.ROCK]: '#6f6e78',
  [Tile.BEDROCK]: '#141118',
  [Tile.GOLD]: '#7a5534',
  [Tile.MUSHROOM]: '#2b211a',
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
      this.drawSenses(grid, overlay.senseFrom, overlay.senseRadius ?? 0);
    }

    // prima i fantasmi, poi il selezionato sopra
    const ordered = [...markers].sort((a, b) => Number(a.selected) - Number(b.selected));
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

  private drawSenses(grid: Grid, from: Point, radius: number): void {
    const { ctx, cell } = this;
    ctx.strokeStyle = 'rgba(120, 220, 255, 0.55)';
    ctx.lineWidth = 1;
    for (const n of NEIGHBORS) {
      ctx.strokeRect((from.x + n.dx) * cell + 0.5, (from.y + n.dy) * cell + 0.5, cell - 1, cell - 1);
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
    ctx.globalAlpha = marker.selected ? 1 : 0.4;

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
    ctx.fillStyle = marker.selected ? '#3fb6e8' : '#c9a227';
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
