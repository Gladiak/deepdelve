/**
 * Grafico della fitness per generazione (DESIGN.md §6.3): massimo, media e mediana.
 */

import type { GenerationStats } from '../evo/population.ts';
import { cssVar, setupCanvas } from './canvas.ts';

const WIDTH = 440;
const HEIGHT = 220;
const PAD = { left: 40, right: 12, top: 14, bottom: 26 };

export class FitnessChart {
  private readonly ctx: CanvasRenderingContext2D;

  constructor(canvas: HTMLCanvasElement) {
    this.ctx = setupCanvas(canvas, WIDTH, HEIGHT);
  }

  render(history: readonly GenerationStats[]): void {
    const { ctx } = this;
    const text = cssVar('--muted', '#888');
    const grid = cssVar('--line', '#444');
    ctx.clearRect(0, 0, WIDTH, HEIGHT);
    ctx.font = '11px system-ui, sans-serif';

    if (history.length === 0) {
      ctx.fillStyle = text;
      ctx.fillText('In attesa della prima generazione…', PAD.left, HEIGHT / 2);
      return;
    }

    const series = [
      { key: 'max' as const, label: 'max', color: cssVar('--pos', '#e8743b'), dash: [] as number[] },
      { key: 'mean' as const, label: 'media', color: cssVar('--accent', '#3fb6e8'), dash: [] as number[] },
      { key: 'median' as const, label: 'mediana', color: cssVar('--muted', '#888'), dash: [4, 3] },
    ];
    const values = history.flatMap((s) => series.map((serie) => s[serie.key]));
    const [yMin, yMax, step] = niceRange(Math.min(0, ...values), Math.max(...values));
    const gens = history.map((s) => s.generation);
    const xMin = Math.min(...gens);
    const xMax = Math.max(xMin + 1, ...gens);
    const plotW = WIDTH - PAD.left - PAD.right;
    const plotH = HEIGHT - PAD.top - PAD.bottom;
    const sx = (g: number): number => PAD.left + ((g - xMin) / (xMax - xMin)) * plotW;
    const sy = (v: number): number => PAD.top + (1 - (v - yMin) / (yMax - yMin)) * plotH;

    // griglia e assi
    ctx.strokeStyle = grid;
    ctx.fillStyle = text;
    ctx.lineWidth = 1;
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    const lines = Math.round((yMax - yMin) / step);
    for (let i = 0; i <= lines; i += 1) {
      const v = yMin + step * i;
      const y = Math.round(sy(v)) + 0.5;
      ctx.globalAlpha = v === 0 ? 1 : 0.5;
      ctx.beginPath();
      ctx.moveTo(PAD.left, y);
      ctx.lineTo(WIDTH - PAD.right, y);
      ctx.stroke();
      ctx.globalAlpha = 1;
      ctx.fillText(formatNumber(v), PAD.left - 6, y);
    }
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    ctx.fillText(`gen ${xMin}`, PAD.left + 18, HEIGHT - PAD.bottom + 8);
    ctx.fillText(`gen ${xMax}`, WIDTH - PAD.right - 22, HEIGHT - PAD.bottom + 8);

    // serie
    for (const serie of series) {
      ctx.strokeStyle = serie.color;
      ctx.lineWidth = serie.key === 'max' ? 1.5 : 2;
      ctx.setLineDash(serie.dash);
      ctx.beginPath();
      history.forEach((s, i) => {
        const x = sx(s.generation);
        const y = sy(s[serie.key]);
        if (i === 0) {
          ctx.moveTo(x, y);
        } else {
          ctx.lineTo(x, y);
        }
      });
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // legenda
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    let lx = WIDTH / 2 - 60;
    for (const serie of series) {
      ctx.strokeStyle = serie.color;
      ctx.lineWidth = 2;
      ctx.setLineDash(serie.dash);
      ctx.beginPath();
      ctx.moveTo(lx, HEIGHT - 8);
      ctx.lineTo(lx + 14, HEIGHT - 8);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = text;
      ctx.fillText(serie.label, lx + 18, HEIGHT - 8);
      lx += 26 + ctx.measureText(serie.label).width;
    }
  }
}

/** Estremi arrotondati e passo "tondo" (1, 2, 5 × 10ⁿ) per le linee della griglia. */
function niceRange(min: number, max: number): [number, number, number] {
  if (max - min < 1e-9) {
    return [min - 1, max + 1, 1];
  }
  const span = max - min;
  const magnitude = 10 ** Math.floor(Math.log10(span / 4));
  const step = [1, 2, 5, 10].map((m) => m * magnitude).find((s) => span / s <= 5) ?? 10 * magnitude;
  return [Math.floor(min / step) * step, Math.ceil(max / step) * step, step];
}

function formatNumber(v: number): string {
  return Math.abs(v) >= 100 ? v.toFixed(0) : Number(v.toFixed(1)).toString();
}
