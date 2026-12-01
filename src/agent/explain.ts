/**
 * "Perché ha scelto questa azione?" in forma di testo, per il terminale.
 *
 * Per ogni input si calcola quanto ha spinto l'uscita dell'azione scelta:
 *
 *     contributo_i = x_i · ∂out/∂x_i
 *
 * (gradiente × input, una misura di "salienza" molto usata). La derivata si
 * ottiene con la stessa regola della catena della backpropagation, partendo
 * dall'uscita scelta e tornando verso gli input. Un contributo positivo ha
 * spinto verso quell'azione, uno negativo contro.
 */

import { getActivation } from '../nn/activations.ts';
import { matTVec, vector } from '../nn/math.ts';
import type { BrainTrace } from './brain.ts';

export interface Contribution {
  readonly input: number;
  readonly value: number;
}

export function explain(trace: BrainTrace, chosen: number): Contribution[] {
  const grad = trace.kind === 'mlp' ? mlpInputGradient(trace, chosen) : graphInputGradient(trace, chosen);
  const inputs = trace.kind === 'mlp' ? trace.forward.activations[0]! : graphInputs(trace);
  return Array.from(grad, (g, i) => ({ input: i, value: g * (inputs[i] ?? 0) }))
    .filter((c) => c.value !== 0)
    .sort((a, b) => Math.abs(b.value) - Math.abs(a.value));
}

function mlpInputGradient(trace: Extract<BrainTrace, { kind: 'mlp' }>, chosen: number): Float64Array {
  const { network, forward } = trace;
  let dA = vector(forward.output.length);
  dA[chosen] = 1;
  for (let l = network.layers.length - 1; l >= 0; l -= 1) {
    const layer = network.layers[l]!;
    const f = getActivation(layer.activation);
    const z = forward.preActivations[l]!;
    const a = forward.activations[l + 1]!;
    const delta = dA.map((d, i) => d * f.derivative(z[i] as number, a[i] as number));
    dA = matTVec(layer.weights, delta);
  }
  return dA;
}

type GraphTrace = Extract<BrainTrace, { kind: 'graph' }>;

function graphInputs(trace: GraphTrace): number[] {
  return trace.nodes.filter((n) => n.kind === 'input').map((n) => n.value);
}

function graphInputGradient(trace: GraphTrace, chosen: number): Float64Array {
  const outputs = trace.nodes.filter((n) => n.kind === 'output');
  const grad = new Map<number, number>(trace.nodes.map((n) => [n.id, 0]));
  grad.set(outputs[chosen]!.id, 1);
  const byId = new Map(trace.nodes.map((n) => [n.id, n]));
  // dai nodi più profondi verso gli input: ogni nodo passa il suo gradiente a chi lo alimenta
  const order = [...trace.nodes].sort((a, b) => b.layer - a.layer || (a.kind === 'output' ? -1 : 1));
  for (const node of order) {
    const g = grad.get(node.id) ?? 0;
    if (g === 0 || node.kind === 'input' || node.kind === 'bias') continue;
    const local = node.kind === 'hidden' ? 1 - node.value * node.value : 1; // tanh' oppure lineare
    for (const e of trace.edges) {
      if (e.to === node.id && byId.has(e.from)) {
        grad.set(e.from, (grad.get(e.from) ?? 0) + g * local * e.weight);
      }
    }
  }
  const inputs = trace.nodes.filter((n) => n.kind === 'input');
  return Float64Array.from(inputs, (n) => grad.get(n.id) ?? 0);
}
