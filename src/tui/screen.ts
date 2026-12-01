/**
 * The terminal screen as a grid of cells (character + colors), then turned
 * into a string with ANSI sequences. Same idea as nodeDwarves
 * (`src/terminal.js`, `src/render/colors.js`): cursor at the top left, 24-bit
 * colors, frames drawn with code page 437 characters.
 *
 * Colors are [r, g, b]; if the terminal does not support 24 bits they are
 * approximated with the 256-color palette.
 */

export type Rgb = readonly [number, number, number];

export type ColorMode = 'truecolor' | '256';

interface Cell {
  ch: string;
  fg: Rgb | null;
  bg: Rgb | null;
  bold: boolean;
}

export interface Style {
  readonly fg?: Rgb | null;
  readonly bg?: Rgb | null;
  readonly bold?: boolean;
}

/** Picks the colors the way most programs do: COLORTERM says whether 24 bits are available. */
export function detectColorMode(env: NodeJS.ProcessEnv = process.env): ColorMode {
  const colorterm = (env.COLORTERM ?? '').toLowerCase();
  if (colorterm.includes('truecolor') || colorterm.includes('24bit')) {
    return 'truecolor';
  }
  // macOS Terminal.app has no 24 bits; iTerm, VS Code, Ghostty, kitty and WezTerm do
  const program = env.TERM_PROGRAM ?? '';
  return ['iTerm.app', 'vscode', 'ghostty', 'WezTerm'].includes(program) || (env.TERM ?? '').includes('kitty') ? 'truecolor' : '256';
}

/** Nearest color in the 6×6×6 cube of the 256-color palette (or in the grayscale ramp). */
export function rgbTo256([r, g, b]: Rgb): number {
  if (Math.abs(r - g) < 10 && Math.abs(g - b) < 10) {
    if (r < 8) return 16;
    if (r > 238) return 231;
    return 232 + Math.round(((r - 8) / 247) * 24);
  }
  const level = (v: number): number => (v < 48 ? 0 : v < 115 ? 1 : Math.min(5, Math.round((v - 35) / 40)));
  return 16 + 36 * level(r) + 6 * level(g) + level(b);
}

export class Screen {
  readonly width: number;
  readonly height: number;
  private readonly cells: Cell[];
  private readonly mode: ColorMode;

  constructor(width: number, height: number, mode: ColorMode) {
    this.width = width;
    this.height = height;
    this.mode = mode;
    this.cells = Array.from({ length: width * height }, () => ({ ch: ' ', fg: null, bg: null, bold: false }));
  }

  /** Writes text starting at (x, y); whatever falls off the screen is clipped. */
  text(x: number, y: number, text: string, style: Style = {}): number {
    if (y < 0 || y >= this.height) {
      return x + [...text].length;
    }
    let cx = x;
    for (const ch of text) {
      if (cx >= 0 && cx < this.width) {
        const cell = this.cells[y * this.width + cx]!;
        cell.ch = ch;
        if (style.fg !== undefined) cell.fg = style.fg;
        if (style.bg !== undefined) cell.bg = style.bg;
        cell.bold = style.bold ?? false;
      }
      cx += 1;
    }
    return cx;
  }

  /** Colors a cell's background without changing its character. */
  background(x: number, y: number, bg: Rgb): void {
    if (x >= 0 && x < this.width && y >= 0 && y < this.height) {
      this.cells[y * this.width + x]!.bg = bg;
    }
  }

  /**
   * Frame in the nodeDwarves style:
   *   ╔═╦═════╦═╗
   *   ║░║     ║░║
   *   ╚═╩═════╩═╝
   * Returns the usable inner area.
   */
  frame(x: number, y: number, w: number, h: number, title: string, color: Rgb, titleColor: Rgb): { x: number; y: number; w: number; h: number } {
    const inner = w - 6;
    this.text(x, y, `╔═╦${'═'.repeat(inner)}╦═╗`, { fg: color });
    for (let row = 1; row < h - 1; row += 1) {
      this.text(x, y + row, '║░║', { fg: color });
      this.text(x + w - 3, y + row, '║░║', { fg: color });
    }
    this.text(x, y + h - 1, `╚═╩${'═'.repeat(inner)}╩═╝`, { fg: color });
    if (title) {
      this.text(x + 4, y, ` ${title} `, { fg: titleColor, bold: true });
    }
    return { x: x + 4, y: y + 1, w: inner - 2, h: h - 2 };
  }

  /** The grid as an ANSI string, changing color only when needed. */
  render(): string {
    const parts: string[] = ['\x1b[H'];
    for (let y = 0; y < this.height; y += 1) {
      let fg: Rgb | null | undefined;
      let bg: Rgb | null | undefined;
      let bold: boolean | undefined;
      for (let x = 0; x < this.width; x += 1) {
        const cell = this.cells[y * this.width + x]!;
        if (cell.fg !== fg || cell.bg !== bg || cell.bold !== bold) {
          parts.push('\x1b[0m');
          if (cell.bold) parts.push('\x1b[1m');
          if (cell.fg) parts.push(this.sgr(38, cell.fg));
          if (cell.bg) parts.push(this.sgr(48, cell.bg));
          fg = cell.fg;
          bg = cell.bg;
          bold = cell.bold;
        }
        parts.push(cell.ch);
      }
      parts.push('\x1b[0m');
      if (y < this.height - 1) parts.push('\r\n');
    }
    return parts.join('');
  }

  /**
   * Only the cells that changed since the previous screen, moving the cursor
   * where needed. Redrawing the whole screen every frame makes the terminal
   * "flicker"; this way only a few bytes go out and, in terminals that support
   * it, synchronized update (DEC 2026) shows them all at once. With a null
   * `prev` or one of a different size it clears and redraws everything; with
   * `repaint` it rewrites every cell without clearing (no flicker, and it
   * fixes the screen if something else has messed it up).
   * Returns an empty string if nothing changed.
   */
  renderDiff(prev: Screen | null, repaint = false): string {
    const clear = !prev || prev.width !== this.width || prev.height !== this.height;
    const full = clear || repaint;
    const parts: string[] = [];
    let cursor = -1;
    let fg: Rgb | null | undefined;
    let bg: Rgb | null | undefined;
    let bold: boolean | undefined;
    for (let i = 0; i < this.cells.length; i += 1) {
      const cell = this.cells[i]!;
      if (!full && sameCell(cell, prev!.cells[i]!)) continue;
      if (cursor !== i) parts.push(`\x1b[${Math.floor(i / this.width) + 1};${(i % this.width) + 1}H`);
      if (fg === undefined || !sameRgb(cell.fg, fg) || !sameRgb(cell.bg, bg ?? null) || cell.bold !== bold) {
        parts.push('\x1b[0m');
        if (cell.bold) parts.push('\x1b[1m');
        if (cell.fg) parts.push(this.sgr(38, cell.fg));
        if (cell.bg) parts.push(this.sgr(48, cell.bg));
        fg = cell.fg;
        bg = cell.bg;
        bold = cell.bold;
      }
      parts.push(cell.ch);
      // at the end of a row the cursor does not wrap by itself: the next cell repositions it
      cursor = (i + 1) % this.width === 0 ? -1 : i + 1;
    }
    if (parts.length === 0) return '';
    return `\x1b[?2026h${clear ? '\x1b[0m\x1b[2J' : ''}${parts.join('')}\x1b[0m\x1b[?2026l`;
  }

  private sgr(base: 38 | 48, rgb: Rgb): string {
    return this.mode === 'truecolor' ? `\x1b[${base};2;${rgb[0]};${rgb[1]};${rgb[2]}m` : `\x1b[${base};5;${rgbTo256(rgb)}m`;
  }
}

/** Color for a signed value (warm positive, cool negative), as in the browser. */
export function signedRgb(value: number, max: number): Rgb {
  const t = max > 0 ? Math.min(1, Math.abs(value) / max) : 0;
  const base: Rgb = [70, 62, 56];
  const target: Rgb = value >= 0 ? [240, 132, 74] : [90, 156, 240];
  return [0, 1, 2].map((i) => Math.round(base[i]! + (target[i]! - base[i]!) * t)) as unknown as Rgb;
}

function sameRgb(a: Rgb | null, b: Rgb | null): boolean {
  return a === b || (a !== null && b !== null && a[0] === b[0] && a[1] === b[1] && a[2] === b[2]);
}

function sameCell(a: Cell, b: Cell): boolean {
  return a.ch === b.ch && a.bold === b.bold && sameRgb(a.fg, b.fg) && sameRgb(a.bg, b.bg);
}
