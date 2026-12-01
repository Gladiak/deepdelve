/**
 * Funzioni di attivazione e loro derivate.
 *
 * Un neurone calcola prima la somma pesata z = w·x + b, poi applica una
 * funzione non lineare a = f(z). Senza non linearità, una pila di strati
 * equivarrebbe a un solo strato lineare: è la f che dà potenza alla rete.
 *
 * Per il backward serve f'(z). Per tanh e sigmoid la derivata si esprime in
 * modo comodo usando l'uscita a = f(z) già calcolata nel forward, per questo
 * `derivative` riceve sia z sia a.
 */

export type ActivationName = 'tanh' | 'sigmoid' | 'relu' | 'linear';

export interface Activation {
  readonly name: ActivationName;
  /** a = f(z) */
  apply(z: number): number;
  /** f'(z), dati z e a = f(z) */
  derivative(z: number, a: number): number;
}

/** tanh: uscita in (-1, 1), centrata in 0.  f'(z) = 1 - tanh²(z) = 1 - a² */
export const tanh: Activation = {
  name: 'tanh',
  apply: (z) => Math.tanh(z),
  derivative: (_z, a) => 1 - a * a,
};

/** sigmoid: uscita in (0, 1), utile come "probabilità".  f'(z) = σ(z)·(1 - σ(z)) = a·(1 - a) */
export const sigmoid: Activation = {
  name: 'sigmoid',
  apply: (z) => 1 / (1 + Math.exp(-z)),
  derivative: (_z, a) => a * (1 - a),
};

/**
 * ReLU: max(0, z). Semplice e veloce; per z < 0 il gradiente è zero
 * (il neurone "muore" se resta sempre spento).  f'(z) = 1 se z > 0, altrimenti 0.
 * In z = 0 la derivata non esiste: per convenzione usiamo 0.
 */
export const relu: Activation = {
  name: 'relu',
  apply: (z) => (z > 0 ? z : 0),
  derivative: (z) => (z > 0 ? 1 : 0),
};

/** Identità: usata in uscita quando vogliamo i valori "grezzi" (es. argmax sulle azioni).  f'(z) = 1 */
export const linear: Activation = {
  name: 'linear',
  apply: (z) => z,
  derivative: () => 1,
};

const ACTIVATIONS: Record<ActivationName, Activation> = { tanh, sigmoid, relu, linear };

/** Le reti salvano il nome dell'attivazione (serializzabile); qui lo si traduce nella funzione. */
export function getActivation(name: ActivationName): Activation {
  return ACTIVATIONS[name];
}
