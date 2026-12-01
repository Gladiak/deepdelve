/**
 * Activation functions and their derivatives.
 *
 * A neuron first computes the weighted sum z = w·x + b, then applies a
 * non-linear function a = f(z). Without non-linearity, a stack of layers
 * would be equivalent to a single linear layer: it is f that gives the network its power.
 *
 * The backward pass needs f'(z). For tanh and sigmoid the derivative can be
 * conveniently expressed using the output a = f(z) already computed in the forward pass,
 * which is why `derivative` receives both z and a.
 */

export type ActivationName = 'tanh' | 'sigmoid' | 'relu' | 'linear';

export interface Activation {
  readonly name: ActivationName;
  /** a = f(z) */
  apply(z: number): number;
  /** f'(z), given z and a = f(z) */
  derivative(z: number, a: number): number;
}

/** tanh: output in (-1, 1), centered at 0.  f'(z) = 1 - tanh²(z) = 1 - a² */
export const tanh: Activation = {
  name: 'tanh',
  apply: (z) => Math.tanh(z),
  derivative: (_z, a) => 1 - a * a,
};

/** sigmoid: output in (0, 1), useful as a "probability".  f'(z) = σ(z)·(1 - σ(z)) = a·(1 - a) */
export const sigmoid: Activation = {
  name: 'sigmoid',
  apply: (z) => 1 / (1 + Math.exp(-z)),
  derivative: (_z, a) => a * (1 - a),
};

/**
 * ReLU: max(0, z). Simple and fast; for z < 0 the gradient is zero
 * (the neuron "dies" if it always stays off).  f'(z) = 1 if z > 0, otherwise 0.
 * At z = 0 the derivative does not exist: by convention we use 0.
 */
export const relu: Activation = {
  name: 'relu',
  apply: (z) => (z > 0 ? z : 0),
  derivative: (z) => (z > 0 ? 1 : 0),
};

/** Identity: used at the output when we want the "raw" values (e.g. argmax over actions).  f'(z) = 1 */
export const linear: Activation = {
  name: 'linear',
  apply: (z) => z,
  derivative: () => 1,
};

const ACTIVATIONS: Record<ActivationName, Activation> = { tanh, sigmoid, relu, linear };

/** Networks store the activation's name (serializable); here it is turned into the function. */
export function getActivation(name: ActivationName): Activation {
  return ACTIVATIONS[name];
}
