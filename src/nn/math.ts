/**
 * Operazioni minime su vettori e matrici.
 *
 * Volutamente semplici: un vettore è un `Float64Array`, una matrice è un
 * `Float64Array` piatto "per righe" (row-major) con le sue dimensioni.
 * Niente ottimizzazioni: ogni funzione deve leggersi come la formula che
 * implementa.
 *
 * Convenzione usata in tutta la libreria `nn`:
 *   una matrice di pesi W ha forma (righe = neuroni in uscita, colonne = neuroni in ingresso),
 *   quindi l'uscita di uno strato è  y = W · x + b.
 */

export type Vector = Float64Array;

export interface Matrix {
  readonly rows: number;
  readonly cols: number;
  /** Elemento (r, c) in posizione r * cols + c. */
  readonly data: Float64Array;
}

// ---------------------------------------------------------------------------
// Creazione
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

/** Riempie la matrice con i valori restituiti, uno per elemento, da `sample`. */
export function fillMatrix(m: Matrix, sample: () => number): Matrix {
  for (let i = 0; i < m.data.length; i += 1) {
    m.data[i] = sample();
  }
  return m;
}

// ---------------------------------------------------------------------------
// Accesso
// ---------------------------------------------------------------------------

export function get(m: Matrix, r: number, c: number): number {
  return m.data[r * m.cols + c] as number;
}

export function set(m: Matrix, r: number, c: number, value: number): void {
  m.data[r * m.cols + c] = value;
}

// ---------------------------------------------------------------------------
// Prodotti
// ---------------------------------------------------------------------------

/**
 * y = M · x   (M: rows × cols, x: cols, y: rows)
 *
 * y[r] = Σ_c  M[r][c] · x[c]
 * È il cuore del forward: ogni neurone in uscita fa la somma pesata degli ingressi.
 */
export function matVec(m: Matrix, x: Vector): Vector {
  assertLength(x, m.cols, 'matVec');
  const y = vector(m.rows);
  for (let r = 0; r < m.rows; r += 1) {
    let sum = 0;
    const rowStart = r * m.cols;
    for (let c = 0; c < m.cols; c += 1) {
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
 * Serve nel backward: riporta l'errore di uno strato verso i suoi ingressi
 * "al contrario" lungo gli stessi pesi.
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
 * M += a ⊗ b   (prodotto esterno: M[r][c] += a[r] · b[c])
 *
 * Nel backward il gradiente dei pesi è proprio  δ ⊗ x_in :
 * ogni peso W[r][c] contribuisce all'errore in proporzione a quanto era
 * "acceso" il suo ingresso x_in[c] e a quanto sbagliava il suo neurone δ[r].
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
// Operazioni elemento per elemento
// ---------------------------------------------------------------------------

/** a + b (nuovo vettore). */
export function add(a: Vector, b: Vector): Vector {
  assertLength(b, a.length, 'add');
  const out = vector(a.length);
  for (let i = 0; i < a.length; i += 1) {
    out[i] = (a[i] as number) + (b[i] as number);
  }
  return out;
}

/** a - b (nuovo vettore). */
export function sub(a: Vector, b: Vector): Vector {
  assertLength(b, a.length, 'sub');
  const out = vector(a.length);
  for (let i = 0; i < a.length; i += 1) {
    out[i] = (a[i] as number) - (b[i] as number);
  }
  return out;
}

/** a ⊙ b, prodotto di Hadamard (nuovo vettore). */
export function hadamard(a: Vector, b: Vector): Vector {
  assertLength(b, a.length, 'hadamard');
  const out = vector(a.length);
  for (let i = 0; i < a.length; i += 1) {
    out[i] = (a[i] as number) * (b[i] as number);
  }
  return out;
}

/** a · k (nuovo vettore). */
export function scale(a: Vector, k: number): Vector {
  return a.map((v) => v * k);
}

/** target += source · k, sul posto. Va bene sia per vettori sia per `matrix.data`. */
export function addScaledInPlace(target: Float64Array, source: Float64Array, k: number): void {
  assertLength(source, target.length, 'addScaledInPlace');
  for (let i = 0; i < target.length; i += 1) {
    target[i] = (target[i] as number) + (source[i] as number) * k;
  }
}

/** Indice del valore massimo (a parità vince il primo). */
export function argmax(a: ArrayLike<number>): number {
  if (a.length === 0) {
    throw new RangeError('argmax di un vettore vuoto');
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
    throw new RangeError(`${where}: lunghezza ${v.length}, attesa ${expected}`);
  }
}
