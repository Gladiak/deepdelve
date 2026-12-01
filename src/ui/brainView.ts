/**
 * Cervello visibile (DESIGN.md §6.2): il grafo della rete del nano selezionato.
 *
 *   - colore del nodo = attivazione corrente (caldo positivo, freddo negativo)
 *   - archi: colore = segno, spessore e opacità = intensità
 *       "pesi"       → il valore del peso w
 *       "contributi" → w · a_in, cioè quanto quel peso sta spingendo *adesso*
 *                      il neurone di arrivo: è la vista che spiega la scelta
 *   - l'azione scelta (argmax dell'output) è cerchiata
 *
 * Disegna sia le reti a strati fissi (MLP) sia i grafi a topologia libera
 * (NEAT, fase 5): in entrambi i casi diventano nodi in colonne + archi pesati.
 */

import type { BrainTrace } from '../agent/brain.ts';
import { get } from '../nn/math.ts';
import type { Network } from '../nn/network.ts';
import { cssVar, pointerPosition, setupCanvas, signedColor } from './canvas.ts';

export type EdgeMode = 'weights' | 'contributions';

export interface BrainSnapshot {
  /** Etichette degli input (sensori + memoria). */
  readonly labels: readonly string[];
  readonly outputLabels: readonly string[];
  /** Senza attivazioni (prima del primo tick) i nodi restano neutri. */
  readonly trace: BrainTrace | { readonly kind: 'idle'; readonly network: Network };
  readonly chosen: number | null;
}

interface GraphNode {
  readonly key: string;
  readonly column: number;
  readonly role: 'input' | 'bias' | 'hidden' | 'output';
  readonly index: number;
  readonly value: number | undefined;
  readonly label: string;
  x: number;
  y: number;
  r: number;
}

interface GraphEdge {
  readonly from: GraphNode;
  readonly to: GraphNode;
  readonly weight: number;
}

const WIDTH = 440;
const TOP = 18;

export class BrainView {
  mode: EdgeMode = 'contributions';
  private readonly canvas: HTMLCanvasElement;
  private ctx: CanvasRenderingContext2D;
  private height = 0;
  private nodes: GraphNode[] = [];
  private edges: GraphEdge[] = [];
  private snapshot: BrainSnapshot | null = null;
  private hovered: GraphNode | null = null;

  constructor(canvas: HTMLCanvasElement, onHover?: (text: string) => void) {
    this.canvas = canvas;
    this.ctx = this.resize(36);

    canvas.addEventListener('mousemove', (event) => {
      const p = pointerPosition(canvas, event, WIDTH, this.height);
      const hit = this.nodes.find((n) => (n.x - p.x) ** 2 + (n.y - p.y) ** 2 <= (n.r + 4) ** 2) ?? null;
      if (hit?.key !== this.hovered?.key) {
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
    if (snapshot) {
      this.buildGraph(snapshot);
    } else {
      this.nodes = [];
      this.edges = [];
    }
    if (this.hovered) {
      this.hovered = this.nodes.find((n) => n.key === this.hovered!.key) ?? null;
    }
    this.redraw();
  }

  /** Altezza adatta al numero di input: righe più fitte quando sono tanti. */
  private resize(inputs: number): CanvasRenderingContext2D {
    const row = inputs <= 36 ? 15.5 : Math.max(9, 560 / inputs);
    const height = Math.ceil(TOP * 2 + inputs * row);
    if (height !== this.height) {
      this.height = height;
      this.ctx = setupCanvas(this.canvas, WIDTH, height);
    }
    return this.ctx;
  }

  // -------------------------------------------------------------------------
  // Dal cervello a nodi e archi
  // -------------------------------------------------------------------------

  private buildGraph(snapshot: BrainSnapshot): void {
    const { trace, labels, outputLabels } = snapshot;
    const nodes: GraphNode[] = [];
    const edges: GraphEdge[] = [];

    if (trace.kind === 'mlp' || trace.kind === 'idle') {
      const network = trace.network;
      const forward = trace.kind === 'mlp' ? trace.forward : null;
      const sizes = network.shape.sizes;
      const byLayer: GraphNode[][] = sizes.map((size, l) =>
        Array.from({ length: size }, (_, i) => {
          const role = l === 0 ? 'input' : l === sizes.length - 1 ? 'output' : 'hidden';
          const label = role === 'input' ? (labels[i] ?? `in${i}`) : role === 'output' ? (outputLabels[i] ?? `out${i}`) : `h${i + 1}`;
          return { key: `${l}:${i}`, column: l, role, index: i, value: forward?.activations[l]?.[i], label, x: 0, y: 0, r: 0 };
        }),
      );
      network.layers.forEach((layer, l) => {
        for (let j = 0; j < layer.weights.rows; j += 1) {
          for (let i = 0; i < layer.weights.cols; i += 1) {
            edges.push({ from: byLayer[l]![i]!, to: byLayer[l + 1]![j]!, weight: get(layer.weights, j, i) });
          }
        }
      });
      nodes.push(...byLayer.flat());
    } else {
      const maxLayer = Math.max(...trace.nodes.map((n) => n.layer));
      const byId = new Map<number, GraphNode>();
      let inputIndex = 0;
      let outputIndex = 0;
      let hiddenIndex = 0;
      for (const n of trace.nodes) {
        const role = n.kind;
        const index = role === 'input' ? inputIndex++ : role === 'output' ? outputIndex++ : hiddenIndex++;
        const label =
          role === 'input' ? (labels[index] ?? `in${index}`) : role === 'output' ? (outputLabels[index] ?? `out${index}`) : role === 'bias' ? 'bias' : `n${n.id}`;
        const column = role === 'output' ? maxLayer : role === 'bias' ? 0 : n.layer;
        const node: GraphNode = { key: `g${n.id}`, column, role, index, value: n.value, label, x: 0, y: 0, r: 0 };
        byId.set(n.id, node);
        nodes.push(node);
      }
      for (const e of trace.edges) {
        const from = byId.get(e.from);
        const to = byId.get(e.to);
        if (from && to) {
          edges.push({ from, to, weight: e.weight });
        }
      }
    }

    const inputs = nodes.filter((n) => n.column === 0).length;
    this.resize(inputs);
    this.layout(nodes);
    this.nodes = nodes;
    this.edges = edges;
  }

  private layout(nodes: GraphNode[]): void {
    const columns = Math.max(...nodes.map((n) => n.column)) + 1;
    const xs = columns === 3 ? [118, 250, 332] : Array.from({ length: columns }, (_, c) => 118 + (214 * c) / Math.max(1, columns - 1));
    const usable = this.height - TOP * 2;
    for (let c = 0; c < columns; c += 1) {
      const column = nodes.filter((n) => n.column === c);
      const isInput = c === 0;
      const isOutput = c === columns - 1;
      const spacing = Math.min(isInput ? usable / Math.max(1, column.length) : 40, usable / Math.max(1, column.length));
      const r = isInput ? Math.min(5, spacing / 2 - 0.5) : isOutput ? 10 : 8;
      const y0 = TOP + 8 + (usable - spacing * (column.length - 1)) / 2;
      column.forEach((node, i) => {
        node.x = xs[c] as number;
        node.y = y0 + i * spacing;
        node.r = r;
      });
    }
  }

  // -------------------------------------------------------------------------
  // Disegno
  // -------------------------------------------------------------------------

  private redraw(): void {
    const { ctx } = this;
    ctx.clearRect(0, 0, WIDTH, this.height);
    const snapshot = this.snapshot;
    if (!snapshot || this.nodes.length === 0) {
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

    // --- archi ---
    const valueOf = (e: GraphEdge): number =>
      this.mode === 'contributions' && e.from.value !== undefined ? e.weight * e.from.value : e.weight;
    const maxByTarget = new Map<number, number>();
    for (const e of this.edges) {
      maxByTarget.set(e.to.column, Math.max(maxByTarget.get(e.to.column) ?? 0, Math.abs(valueOf(e))));
    }
    const sorted = [...this.edges].sort((a, b) => Math.abs(valueOf(a)) - Math.abs(valueOf(b)));
    for (const e of sorted) {
      const v = valueOf(e);
      const max = maxByTarget.get(e.to.column) ?? 0;
      const t = max > 0 ? Math.abs(v) / max : 0;
      if (t < 0.06) {
        continue;
      }
      if (this.hovered && e.from !== this.hovered && e.to !== this.hovered) {
        continue;
      }
      ctx.strokeStyle = signedColor(v, max, pos, neg, 0.05);
      ctx.lineWidth = 0.4 + 2.6 * t;
      ctx.beginPath();
      ctx.moveTo(e.from.x + e.from.r, e.from.y);
      if (e.to.column <= e.from.column) {
        // arco "all'indietro" o nella stessa colonna (possibile nei grafi NEAT): curva
        ctx.quadraticCurveTo((e.from.x + e.to.x) / 2 + 30, (e.from.y + e.to.y) / 2 - 30, e.to.x - e.to.r, e.to.y);
      } else {
        ctx.lineTo(e.to.x - e.to.r, e.to.y);
      }
      ctx.stroke();
    }

    // --- nodi ---
    const outputs = this.nodes.filter((n) => n.role === 'output');
    const outputMax = Math.max(1e-9, ...outputs.map((n) => Math.abs(n.value ?? 0)));
    const inputFont = Math.max(7.5, Math.min(10.5, (this.nodes.find((n) => n.role === 'input')?.r ?? 5) * 2 + 0.5));
    for (const node of this.nodes) {
      const a = node.value;
      const scale = node.role === 'output' ? outputMax : 1;
      ctx.fillStyle = a === undefined ? cssVar('--panel-2', '#333') : signedColor(a, scale, pos, neg, 0.08);
      ctx.strokeStyle = node === this.hovered ? text : line;
      ctx.lineWidth = node === this.hovered ? 2 : 1;
      ctx.beginPath();
      ctx.arc(node.x, node.y, Math.max(2, node.r), 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();

      if (node.column === 0) {
        ctx.font = `${inputFont}px ui-monospace, SFMono-Regular, Menlo, monospace`;
        ctx.fillStyle = a ? text : muted;
        ctx.textAlign = 'right';
        ctx.textBaseline = 'middle';
        ctx.fillText(node.label, node.x - node.r - 6, node.y);
      } else if (node.role === 'output') {
        const isChosen = snapshot.chosen === node.index;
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
        ctx.fillText(a === undefined ? node.label : `${node.label} ${a.toFixed(2)}`, node.x + node.r + 8, node.y);
      }
    }

    // intestazioni delle colonne
    ctx.fillStyle = muted;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'alphabetic';
    ctx.font = '11px system-ui, sans-serif';
    const columns = Math.max(...this.nodes.map((n) => n.column)) + 1;
    for (let c = 0; c < columns; c += 1) {
      const n = this.nodes.find((node) => node.column === c);
      if (n) {
        ctx.fillText(c === 0 ? 'input' : c === columns - 1 ? 'azioni' : columns === 3 ? 'nascosto' : '', n.x, 11);
      }
    }
  }

  private describe(node: GraphNode): string {
    const value = node.value === undefined ? '' : ` = ${node.value.toFixed(3)}`;
    switch (node.role) {
      case 'input':
        return `input ${node.label}${value}`;
      case 'output':
        return `azione ${node.label}${value}`;
      case 'bias':
        return 'bias (sempre 1)';
      default: {
        const incoming = this.edges.filter((e) => e.to === node).length;
        return `neurone ${node.label}${value} · ${incoming} archi in ingresso`;
      }
    }
  }
}
