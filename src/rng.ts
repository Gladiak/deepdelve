/**
 * Generatore di numeri casuali con seed.
 *
 * Ogni parte stocastica del progetto riceve un `Rng` passato esplicitamente:
 * niente `Math.random()`, così ogni run è riproducibile a partire dal seed.
 *
 * L'algoritmo è mulberry32, portato da nodeDwarves (`src/session_random.js`).
 * È piccolo, veloce e ha uno stato di soli 32 bit, che si può salvare e
 * ripristinare con `getState()` / `fromState()`.
 */

const UINT32_RANGE = 4294967296; // 2^32

export interface RngState {
  readonly seed: number;
  readonly state: number;
  readonly draws: number;
}

export class Rng {
  readonly seed: number;
  private state: number;
  private drawCount: number;

  constructor(seed: number) {
    if (!Number.isInteger(seed) || seed < 0 || seed > 0xffffffff) {
      throw new RangeError(`Il seed deve essere un intero tra 0 e 2^32-1, ricevuto ${seed}`);
    }
    this.seed = seed;
    this.state = seed;
    this.drawCount = 0;
  }

  /** Ricrea un generatore esattamente nel punto in cui era stato salvato. */
  static fromState(saved: RngState): Rng {
    const rng = new Rng(saved.seed);
    rng.state = saved.state >>> 0;
    rng.drawCount = saved.draws;
    return rng;
  }

  getState(): RngState {
    return { seed: this.seed, state: this.state, draws: this.drawCount };
  }

  /** Numero di estrazioni fatte finora (utile per il debug della riproducibilità). */
  get draws(): number {
    return this.drawCount;
  }

  /** Float uniforme in [0, 1). Passo base di mulberry32. */
  next(): number {
    this.state = (this.state + 0x6d2b79f5) >>> 0;
    this.drawCount += 1;
    let t = this.state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / UINT32_RANGE;
  }

  /** Float uniforme in [min, max). */
  range(min: number, max: number): number {
    return min + (max - min) * this.next();
  }

  /** Intero uniforme in [min, max], estremi inclusi. */
  int(min: number, max: number): number {
    if (!Number.isInteger(min) || !Number.isInteger(max) || max < min) {
      throw new RangeError(`Intervallo intero non valido: [${min}, ${max}]`);
    }
    return min + Math.floor(this.next() * (max - min + 1));
  }

  /** true con probabilità p. */
  chance(p: number): boolean {
    return this.next() < p;
  }

  /**
   * Campione da una normale N(mean, sigma²) con la trasformata di Box–Muller.
   *
   * Da due uniformi u1, u2 in (0, 1]:
   *   z = sqrt(-2 ln u1) · cos(2π u2)  è distribuito come N(0, 1).
   * La trasformata ne produce due; per semplicità ne usiamo uno solo
   * e scartiamo l'altro, così lo stato dipende solo dal numero di chiamate.
   */
  gaussian(mean = 0, sigma = 1): number {
    const u1 = 1 - this.next(); // in (0, 1]: evita log(0)
    const u2 = this.next();
    const z = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
    return mean + sigma * z;
  }

  /** Elemento a caso di un array non vuoto. */
  pick<T>(items: readonly T[]): T {
    if (items.length === 0) {
      throw new RangeError('pick() su un array vuoto');
    }
    return items[this.int(0, items.length - 1)] as T;
  }

  /** Mescola l'array sul posto (Fisher–Yates) e lo restituisce. */
  shuffle<T>(items: T[]): T[] {
    for (let i = items.length - 1; i > 0; i -= 1) {
      const j = this.int(0, i);
      const tmp = items[i] as T;
      items[i] = items[j] as T;
      items[j] = tmp;
    }
    return items;
  }
}

/**
 * Deriva un seed a 32 bit da un seed base e da una lista di "etichette"
 * (es. `deriveSeed(runSeed, 'map', generation, mapIndex)`).
 *
 * Usa l'hash FNV-1a (lo stesso usato in nodeDwarves per i nomi dei luoghi):
 * etichette diverse danno stream indipendenti, sempre riproducibili.
 */
export function deriveSeed(base: number, ...parts: ReadonlyArray<string | number>): number {
  const FNV_OFFSET = 2166136261;
  const FNV_PRIME = 16777619;
  let hash = FNV_OFFSET;
  const text = [base, ...parts].join('|');
  for (let i = 0; i < text.length; i += 1) {
    hash ^= text.charCodeAt(i);
    hash = Math.imul(hash, FNV_PRIME);
  }
  return hash >>> 0;
}
