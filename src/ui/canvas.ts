/** Utilities shared by the canvas panels. */

/** Sets up a canvas that stays sharp on HiDPI screens: fixed CSS size, buffer × devicePixelRatio. */
export function setupCanvas(canvas: HTMLCanvasElement, width: number, height: number): CanvasRenderingContext2D {
  const dpr = Math.max(1, Math.round(window.devicePixelRatio || 1));
  canvas.width = width * dpr;
  canvas.height = height * dpr;
  canvas.style.aspectRatio = `${width} / ${height}`;
  const ctx = canvas.getContext('2d');
  if (!ctx) {
    throw new Error('Canvas 2D not available');
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return ctx;
}

/** Value of a theme CSS variable (canvases follow the light/dark theme). */
export function cssVar(name: string, fallback: string): string {
  const value = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  return value || fallback;
}

/** Converts a "#rrggbb" color to [r, g, b]. */
export function hexToRgb(hex: string): [number, number, number] {
  const clean = hex.replace('#', '');
  const n = Number.parseInt(clean.length === 3 ? [...clean].map((c) => c + c).join('') : clean, 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

/**
 * Color for a signed value: warm if positive, cool if negative,
 * more intense the closer |value| gets to `max`.
 */
export function signedColor(value: number, max: number, positive: string, negative: string, minAlpha = 0): string {
  const t = max > 0 ? Math.min(1, Math.abs(value) / max) : 0;
  const [r, g, b] = hexToRgb(value >= 0 ? positive : negative);
  return `rgba(${r}, ${g}, ${b}, ${(minAlpha + (1 - minAlpha) * t).toFixed(3)})`;
}

/** Pointer position in the canvas's CSS coordinates. */
export function pointerPosition(canvas: HTMLCanvasElement, event: MouseEvent, width: number, height: number): { x: number; y: number } {
  const rect = canvas.getBoundingClientRect();
  return {
    x: ((event.clientX - rect.left) / rect.width) * width,
    y: ((event.clientY - rect.top) / rect.height) * height,
  };
}
