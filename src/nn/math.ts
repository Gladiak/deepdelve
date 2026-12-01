/**
 * Minimal operations on vectors and matrices.
 *
 * Deliberately simple: a vector is a `Float64Array`, a matrix is a flat
 * row-major `Float64Array` together with its dimensions.
 * No optimizations: every function should read like the formula it
 * implements.
 *
 * Convention used throughout the `nn` library:
 *   a weight matrix W has shape (rows = output neurons, columns = input neurons),
 *   so the output of a layer is  y = W · x + b.
 */

export type Vector = Float64Array;

export interface Matrix {
  readonly rows: number;
  readonly cols: number;
  /** Element (r, c) at position r * cols + c. */
  readonly data: Float64Array;
}

// ---------------------------------------------------------------------------
// Creation
// ---------------------------------------------------------------------------

export function vector(length: number): Vector {
  return new Float64Array(length);
}

export function vectorFrom(values: ArrayLike<number>): Vector {
  return Float64Array.from(values);
}

export function matrix(rows: number, cols: number): Matrix {
  return { rows, cols, data: new Float64Array(rows * cols) };
}

export function cloneMatrix(m: Matrix): Matrix {
  return { rows: m.rows, cols: m.cols, data: m.data.slice() };
}

/** Fills the matrix with the values returned by `sample`, one per element. */
export function fillMatrix(m: Matrix, sample: () => number): Matrix {
  for (let i = 0; i < m.data.length; i += 1) {
    m.data[i] = sample();
  }
  return m;
}

// ---------------------------------------------------------------------------
// Access
// ---------------------------------------------------------------------------

export function get(m: Matrix, r: number, c: number): number {
  return m.data[r * m.cols + c] as number;
}

export function set(m: Matrix, r: number, c: number, value: number): void {
  m.data[r * m.cols + c] = value;
}

// ---------------------------------------------------------------------------
// Products
// ---------------------------------------------------------------------------

/**
 * y = M · x   (M: rows × cols, x: cols, y: rows)
 *
 * y[r] = Σ_c  M[r][c] · x[c]
 * This is the heart of the forward pass: every output neuron computes the weighted sum of its inputs.
 */
export function matVec(m: Matrix, x: Vector): Vector {
  assertLength(x, m.cols, 'matVec');
  // The dwarf's inputs are mostly zeros (one-hot neighbours, senses not yet
  // bought), so only the columns with x[c] ≠ 0 are summed. The result is the
  // same to the last bit: a skipped term is w·0 = ±0, and adding ±0 never
  // changes a sum that starts at +0 (it can't become −0). The order of the
  // terms that remain is unchanged.
  const active: number[] = [];
  for (let c = 0; c < m.cols; c += 1) {
    if ((x[c] as number) !== 0) active.push(c);
  }
  const y = vector(m.rows);
  for (let r = 0; r < m.rows; r += 1) {
    let sum = 0;
    const rowStart = r * m.cols;
    for (let k = 0; k < active.length; k += 1) {
      const c = active[k] as number;
      sum += (m.data[rowStart + c] as number) * (x[c] as number);
    }
    y[r] = sum;
  }
  return y;
}

/**
 * y = Mᵀ · x   (M: rows × cols, x: rows, y: cols)
 *
 * y[c] = Σ_r  M[r][c] · x[r]
 * Used in the backward pass: it carries a layer's error back to its inputs,
 * "in reverse" along the same weights.
 */
export function matTVec(m: Matrix, x: Vector): Vector {
  assertLength(x, m.rows, 'matTVec');
  const y = vector(m.cols);
  for (let r = 0; r < m.rows; r += 1) {
    const xr = x[r] as number;
    const rowStart = r * m.cols;
    for (let c = 0; c < m.cols; c += 1) {
      y[c] = (y[c] as number) + (m.data[rowStart + c] as number) * xr;
    }
  }
  return y;
}

/**
 * M += a ⊗ b   (outer product: M[r][c] += a[r] · b[c])
 *
 * In the backward pass the weight gradient is exactly  δ ⊗ x_in :
 * each weight W[r][c] contributes to the error in proportion to how "active"
 * its input x_in[c] was and to how wrong its neuron δ[r] was.
 */
export function addOuterInPlace(m: Matrix, a: Vector, b: Vector): void {
  assertLength(a, m.rows, 'addOuterInPlace (a)');
  assertLength(b, m.cols, 'addOuterInPlace (b)');
  for (let r = 0; r < m.rows; r += 1) {
    const ar = a[r] as number;
    const rowStart = r * m.cols;
    for (let c = 0; c < m.cols; c += 1) {
      m.data[rowStart + c] = (m.data[rowStart + c] as number) + ar * (b[c] as number);
    }
  }
}

export function dot(a: Vector, b: Vector): number {
  assertLength(b, a.length, 'dot');
  let sum = 0;
  for (let i = 0; i < a.length; i += 1) {
    sum += (a[i] as number) * (b[i] as number);
  }
  return sum;
}

// ---------------------------------------------------------------------------
// Element-wise operations
// ---------------------------------------------------------------------------

/** a + b (new vector). */
export function add(a: Vector, b: Vector): Vector {
  assertLength(b, a.length, 'add');
  const out = vector(a.length);
  for (let i = 0; i < a.length; i += 1) {
    out[i] = (a[i] as number) + (b[i] as number);
  }
  return out;
}

/** a - b (new vector). */
export function sub(a: Vector, b: Vector): Vector {
  assertLength(b, a.length, 'sub');
  const out = vector(a.length);
  for (let i = 0; i < a.length; i += 1) {
    out[i] = (a[i] as number) - (b[i] as number);
  }
  return out;
}

/** a ⊙ b, Hadamard product (new vector). */
export function hadamard(a: Vector, b: Vector): Vector {
  assertLength(b, a.length, 'hadamard');
  const out = vector(a.length);
  for (let i = 0; i < a.length; i += 1) {
    out[i] = (a[i] as number) * (b[i] as number);
  }
  return out;
}

/** a · k (new vector). */
export function scale(a: Vector, k: number): Vector {
  return a.map((v) => v * k);
}

/** target += source · k, in place. Works both for vectors and for `matrix.data`. */
export function addScaledInPlace(target: Float64Array, source: Float64Array, k: number): void {
  assertLength(source, target.length, 'addScaledInPlace');
  for (let i = 0; i < target.length; i += 1) {
    target[i] = (target[i] as number) + (source[i] as number) * k;
  }
}

/** Index of the maximum value (on ties the first one wins). */
export function argmax(a: ArrayLike<number>): number {
  if (a.length === 0) {
    throw new RangeError('argmax of an empty vector');
  }
  let best = 0;
  for (let i = 1; i < a.length; i += 1) {
    if ((a[i] as number) > (a[best] as number)) {
      best = i;
    }
  }
  return best;
}

// ---------------------------------------------------------------------------

function assertLength(v: ArrayLike<number>, expected: number, where: string): void {
  if (v.length !== expected) {
    throw new RangeError(`${where}: length ${v.length}, expected ${expected}`);
  }
}
