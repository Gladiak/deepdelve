/**
 * Cervello visibile (DESIGN.md §6.2): il grafo della rete del nano selezionato.
 *
 *   - colore del nodo = attivazione corrente (caldo positivo, freddo negativo)
 *   - archi: colore = segno, spessore e opacità = intensità
 *       "pesi"       → il valore del peso w
 *       "contributi" → w · a_in, cioè quanto quel peso sta spingendo *adesso*
 *                      il neurone di arrivo: è la vista che spiega la scelta
 *   - l'azione scelta (argmax dell'output) è cerchiata
 */

import { get } from '../nn/math.ts';
import type { ForwardResult, Network } from '../nn/network.ts';
import { cssVar, pointerPosition, setupCanvas, signedColor } from './canvas.ts';

export type EdgeMode = 'weights' | 'contributions';

export interface BrainSnapshot {
  readonly network: Network;
  readonly forward: ForwardResult | null;
  readonly chosen: number | null;
}

interface NodePosition {
  readonly layer: number;
  readonly index: number;
  readonly x: number;
  readonly y: number;
  readonly r: number;
}

const WIDTH = 440;
const TOP = 18;
const ROW = 15.5;

export class BrainView {
  mode: EdgeMode = 'contributions';
  private readonly canvas: HTMLCanvasElement;
  private readonly ctx: CanvasRenderingContext2D;
  private readonly height: number;
  private readonly inputLabels: readonly string[];
  private readonly outputLabels: readonly string[];
  private nodes: NodePosition[] = [];
  private snapshot: BrainSnapshot | null = null;
  private hovered: NodePosition | null = null;

  constructor(canvas: HTMLCanvasElement, inputLabels: readonly string[], outputLabels: readonly string[], onHover?: (text: string) => void) {
    this.canvas = canvas;
    this.inputLabels = inputLabels;
    this.outputLabels = outputLabels;
    this.height = Math.ceil(TOP * 2 + inputLabels.length * ROW);
    this.ctx = setupCanvas(canvas, WIDTH, this.height);

    canvas.addEventListener('mousemove', (event) => {
      const p = pointerPosition(canvas, event, WIDTH, this.height);
      const hit = this.nodes.find((n) => (n.x - p.x) ** 2 + (n.y - p.y) ** 2 <= (n.r + 4) ** 2) ?? null;
      if (hit !== this.hovered) {
        this.hovered = hit;
        onHover?.(hit ? this.describe(hit) : '');
        this.redraw();
      }
    });
    canvas.addEventListener('mouseleave', () => {
      this.hovered = null;
      onHover?.('');
      this.redraw();
    });
  }

  render(snapshot: BrainSnapshot | null): void {
    this.snapshot = snapshot;
    this.redraw();
  }

  private redraw(): void {
    const { ctx } = this;
    ctx.clearRect(0, 0, WIDTH, this.height);
    const snapshot = this.snapshot;
    if (!snapshot) {
      ctx.fillStyle = cssVar('--muted', '#888');
      ctx.font = '13px system-ui, sans-serif';
      ctx.fillText('Nessun nano selezionato', 20, 30);
      return;
    }
    const pos = cssVar('--pos', '#e8743b');
    const neg = cssVar('--neg', '#3f8ce0');
    const text = cssVar('--text', '#ddd');
    const muted = cssVar('--muted', '#888');
    const line = cssVar('--line', '#444');
    const accent = cssVar('--accent', '#3fb6e8');

    const { network, forward, chosen } = snapshot;
    this.nodes = this.layout(network);
    const at = (layer: number, index: number): NodePosition =>
      this.nodes.find((n) => n.layer === layer && n.index === index)!;

    // --- archi ---
    network.layers.forEach((layer, l) => {
      const aPrev = forward?.activations[l];
      const values: Array<{ i: number; j: number; v: number }> = [];
      let max = 0;
      for (let j = 0; j < layer.weights.rows; j += 1) {
        for (let i = 0; i < layer.weights.cols; i += 1) {
          const w = get(layer.weights, j, i);
          const v = this.mode === 'contributions' && aPrev ? w * (aPrev[i] as number) : w;
          max = Math.max(max, Math.abs(v));
          values.push({ i, j, v });
        }
      }
      values.sort((a, b) => Math.abs(a.v) - Math.abs(b.v));
      for (const { i, j, v } of values) {
        const t = max > 0 ? Math.abs(v) / max : 0;
        if (t < 0.06) {
          continue;
        }
        const highlight = this.hovered && ((this.hovered.layer === l && this.hovered.index === i) || (this.hovered.layer === l + 1 && this.hovered.index === j));
        if (this.hovered && !highlight) {
          continue;
        }
        const from = at(l, i);
        const to = at(l + 1, j);
        ctx.strokeStyle = signedColor(v, max, pos, neg, 0.05);
        ctx.lineWidth = 0.4 + 2.6 * t;
        ctx.beginPath();
        ctx.moveTo(from.x + from.r, from.y);
        ctx.lineTo(to.x - to.r, to.y);
        ctx.stroke();
      }
    });

    // --- nodi ---
    const outputMax = forward ? Math.max(1e-9, ...Array.from(forward.output, Math.abs)) : 1;
    ctx.font = '10.5px ui-monospace, SFMono-Regular, Menlo, monospace';
    for (const node of this.nodes) {
      const a = forward?.activations[node.layer]?.[node.index];
      const scale = node.layer === network.layers.length ? outputMax : 1;
      ctx.fillStyle = a === undefined ? cssVar('--panel-2', '#333') : signedColor(a, scale, pos, neg, 0.08);
      ctx.strokeStyle = node === this.hovered ? text : line;
      ctx.lineWidth = node === this.hovered ? 2 : 1;
      ctx.beginPath();
      ctx.arc(node.x, node.y, node.r, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();

      if (node.layer === 0) {
        ctx.fillStyle = a ? text : muted;
        ctx.textAlign = 'right';
        ctx.textBaseline = 'middle';
        ctx.fillText(this.inputLabels[node.index] ?? '', node.x - node.r - 6, node.y);
      } else if (node.layer === network.layers.length) {
        const isChosen = chosen === node.index;
        if (isChosen) {
          ctx.strokeStyle = accent;
          ctx.lineWidth = 2.5;
          ctx.beginPath();
          ctx.arc(node.x, node.y, node.r + 4, 0, Math.PI * 2);
          ctx.stroke();
        }
        ctx.fillStyle = isChosen ? text : muted;
        ctx.textAlign = 'left';
        ctx.textBaseline = 'middle';
        ctx.font = `${isChosen ? '600 ' : ''}12px ui-monospace, SFMono-Regular, Menlo, monospace`;
        const label = this.outputLabels[node.index] ?? '';
        ctx.fillText(a === undefined ? label : `${label} ${a.toFixed(2)}`, node.x + node.r + 8, node.y);
        ctx.font = '10.5px ui-monospace, SFMono-Regular, Menlo, monospace';
      }
    }

    // intestazioni delle colonne
    ctx.fillStyle = muted;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'alphabetic';
    ctx.font = '11px system-ui, sans-serif';
    const columns = network.shape.sizes.length;
    const titles = ['input', ...Array.from({ length: columns - 2 }, () => 'nascosto'), 'azioni'];
    titles.forEach((title, l) => {
      const n = at(l, 0);
      ctx.fillText(title, n.x, 11);
    });
  }

  private layout(network: Network): NodePosition[] {
    const sizes = network.shape.sizes;
    const xs = sizes.length === 3 ? [118, 262, 352] : sizes.map((_, l) => 118 + (234 * l) / (sizes.length - 1));
    const nodes: NodePosition[] = [];
    const usable = this.height - TOP * 2;
    sizes.forEach((size, l) => {
      const spacing = Math.min(l === 0 ? ROW : 40, usable / size);
      const r = l === 0 ? 5 : l === sizes.length - 1 ? 10 : 8;
      const total = spacing * (size - 1);
      const y0 = TOP + 8 + (usable - total) / 2;
      for (let i = 0; i < size; i += 1) {
        nodes.push({ layer: l, index: i, x: xs[l] as number, y: y0 + i * spacing, r });
      }
    });
    return nodes;
  }

  private describe(node: NodePosition): string {
    const snapshot = this.snapshot;
    const a = snapshot?.forward?.activations[node.layer]?.[node.index];
    const value = a === undefined ? '' : ` = ${a.toFixed(3)}`;
    if (node.layer === 0) {
      return `input ${this.inputLabels[node.index]}${value}`;
    }
    if (snapshot && node.layer === snapshot.network.layers.length) {
      return `azione ${this.outputLabels[node.index]}${value}`;
    }
    const bias = snapshot?.network.layers[node.layer - 1]?.biases[node.index];
    return `neurone nascosto h${node.index + 1}${value}${bias === undefined ? '' : ` · bias ${bias.toFixed(2)}`}`;
  }
}
