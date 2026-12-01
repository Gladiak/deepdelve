/**
 * Fractal 2D value noise, ported from nodeDwarves (`src/state/terrain.js`).
 *
 * The idea: every integer point (x, y) of the grid gets a pseudo-random value
 * in [0, 1] (from a hash: no state, always the same for the same seed).
 * Between integer points we interpolate smoothly. Summing several "octaves"
 * with rising frequency and falling amplitude gives natural shapes: large
 * tunnels with jagged edges.
 */

/** Pseudo-random value in [0, 1] for the integer point (x, y). */
function latticeValue(x: number, y: number, seed: number): number {
  let h = (seed >>> 0) ^ Math.imul(x, 374761393) ^ Math.imul(y, 668265263);
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  h = (h ^ (h >>> 16)) >>> 0;
  return h / 4294967295;
}

/** "Smoothstep" curve: 3t² - 2t³, makes the interpolation smooth at cell edges. */
function fade(t: number): number {
  return t * t * (3 - 2 * t);
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

/** Single-octave value noise, in [0, 1]. */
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
 * Sum of `octaves` octaves: each octave has frequency × `lacunarity` and
 * amplitude × `persistence` relative to the previous one. Result in [0, 1].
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
    // a different seed per octave, so the octaves do not line up with each other
    value += smoothValueNoise(x * frequency, y * frequency, seed + i * 1013) * amplitude;
    max += amplitude;
    amplitude *= persistence;
    frequency *= lacunarity;
  }
  return max > 0 ? value / max : 0;
}
