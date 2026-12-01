/**
 * Il cervello del nano: dalla percezione all'azione.
 *
 *   sensori → rete (forward) → 5 valori, uno per azione → vince il più alto (argmax)
 */

import { ACTIONS, type Action } from '../config.ts';
import { argmax } from '../nn/math.ts';
import { forward, type ForwardResult, type Network } from '../nn/network.ts';

export interface Decision {
  readonly action: Action;
  readonly actionIndex: number;
  /** Tutte le attivazioni: servono al pannello "cervello visibile". */
  readonly forward: ForwardResult;
}

export function decide(brain: Network, input: Float64Array): Decision {
  const result = forward(brain, input);
  const actionIndex = argmax(result.output);
  return { action: ACTIONS[actionIndex] as Action, actionIndex, forward: result };
}
