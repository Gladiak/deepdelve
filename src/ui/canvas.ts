/** Utility condivise dai pannelli su canvas. */

/** Prepara un canvas nitido sugli schermi HiDPI: dimensioni CSS fisse, buffer × devicePixelRatio. */
export function setupCanvas(canvas: HTMLCanvasElement, width: number, height: number): CanvasRenderingContext2D {
  const dpr = Math.max(1, Math.round(window.devicePixelRatio || 1));
  canvas.width = width * dpr;
  canvas.height = height * dpr;
  canvas.style.aspectRatio = `${width} / ${height}`;
  const ctx = canvas.getContext('2d');
  if (!ctx) {
    throw new Error('Canvas 2D non disponibile');
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return ctx;
}

/** Valore di una variabile CSS del tema (i canvas seguono tema chiaro/scuro). */
export function cssVar(name: string, fallback: string): string {
  const value = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  return value || fallback;
}

/** Converte un colore "#rrggbb" in [r, g, b]. */
export function hexToRgb(hex: string): [number, number, number] {
  const clean = hex.replace('#', '');
  const n = Number.parseInt(clean.length === 3 ? [...clean].map((c) => c + c).join('') : clean, 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

/**
 * Colore per un valore con segno: caldo se positivo, freddo se negativo,
 * più intenso quanto più |value| si avvicina a `max`.
 */
export function signedColor(value: number, max: number, positive: string, negative: string, minAlpha = 0): string {
  const t = max > 0 ? Math.min(1, Math.abs(value) / max) : 0;
  const [r, g, b] = hexToRgb(value >= 0 ? positive : negative);
  return `rgba(${r}, ${g}, ${b}, ${(minAlpha + (1 - minAlpha) * t).toFixed(3)})`;
}

/** Posizione del puntatore in coordinate CSS del canvas. */
export function pointerPosition(canvas: HTMLCanvasElement, event: MouseEvent, width: number, height: number): { x: number; y: number } {
  const rect = canvas.getBoundingClientRect();
  return {
    x: ((event.clientX - rect.left) / rect.width) * width,
    y: ((event.clientY - rect.top) / rect.height) * height,
  };
}
