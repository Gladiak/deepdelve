/**
 * Value noise 2D frattale, portato da nodeDwarves (`src/state/terrain.js`).
 *
 * L'idea: a ogni punto intero (x, y) della griglia si assegna un valore
 * pseudo-casuale in [0, 1] (con un hash: niente stato, sempre lo stesso per
 * lo stesso seed). Tra i punti interi si interpola in modo morbido. Sommando
 * più "ottave" a frequenza crescente e ampiezza decrescente si ottengono
 * forme naturali: grandi gallerie con bordi frastagliati.
 */

/** Valore pseudo-casuale in [0, 1] per il punto intero (x, y). */
function latticeValue(x: number, y: number, seed: number): number {
  let h = (seed >>> 0) ^ Math.imul(x, 374761393) ^ Math.imul(y, 668265263);
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  h = (h ^ (h >>> 16)) >>> 0;
  return h / 4294967295;
}

/** Curva "smoothstep": 3t² - 2t³, rende l'interpolazione morbida ai bordi delle celle. */
function fade(t: number): number {
  return t * t * (3 - 2 * t);
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

/** Value noise a una sola ottava, in [0, 1]. */
export function smoothValueNoise(x: number, y: number, seed: number): number {
  const x0 = Math.floor(x);
  const y0 = Math.floor(y);
  const sx = fade(x - x0);
  const sy = fade(y - y0);
  const top = lerp(latticeValue(x0, y0, seed), latticeValue(x0 + 1, y0, seed), sx);
  const bottom = lerp(latticeValue(x0, y0 + 1, seed), latticeValue(x0 + 1, y0 + 1, seed), sx);
  return lerp(top, bottom, sy);
}

/**
 * Somma di `octaves` ottave: ogni ottava ha frequenza × `lacunarity` e
 * ampiezza × `persistence` rispetto alla precedente. Risultato in [0, 1].
 */
export function fractalNoise(
  x: number,
  y: number,
  seed: number,
  octaves = 3,
  persistence = 0.5,
  lacunarity = 2,
): number {
  let amplitude = 1;
  let frequency = 1;
  let value = 0;
  let max = 0;
  for (let i = 0; i < octaves; i += 1) {
    // seed diverso per ottava, così le ottave non sono allineate tra loro
    value += smoothValueNoise(x * frequency, y * frequency, seed + i * 1013) * amplitude;
    max += amplitude;
    amplitude *= persistence;
    frequency *= lacunarity;
  }
  return max > 0 ? value / max : 0;
}
