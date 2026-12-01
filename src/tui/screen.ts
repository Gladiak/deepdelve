/**
 * Schermo del terminale come griglia di celle (carattere + colori), poi
 * convertita in una stringa con le sequenze ANSI. Stessa idea di nodeDwarves
 * (`src/terminal.js`, `src/render/colors.js`): cursore in alto a sinistra,
 * colori a 24 bit, cornici con i caratteri della code page 437.
 *
 * I colori sono [r, g, b]; se il terminale non supporta i 24 bit vengono
 * approssimati con la palette a 256 colori.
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

/** Sceglie i colori come fa la maggior parte dei programmi: COLORTERM dice se ci sono i 24 bit. */
export function detectColorMode(env: NodeJS.ProcessEnv = process.env): ColorMode {
  const colorterm = (env.COLORTERM ?? '').toLowerCase();
  if (colorterm.includes('truecolor') || colorterm.includes('24bit')) {
    return 'truecolor';
  }
  // Terminal.app di macOS non ha i 24 bit; iTerm, VS Code, Ghostty, kitty e WezTerm sì
  const program = env.TERM_PROGRAM ?? '';
  return ['iTerm.app', 'vscode', 'ghostty', 'WezTerm'].includes(program) || (env.TERM ?? '').includes('kitty') ? 'truecolor' : '256';
}

/** Colore più vicino nel cubo 6×6×6 della palette a 256 colori (o nella scala di grigi). */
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

  /** Scrive un testo a partire da (x, y); quello che esce dallo schermo viene tagliato. */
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

  /** Colora lo sfondo di una cella senza cambiarne il carattere. */
  background(x: number, y: number, bg: Rgb): void {
    if (x >= 0 && x < this.width && y >= 0 && y < this.height) {
      this.cells[y * this.width + x]!.bg = bg;
    }
  }

  /**
   * Cornice nello stile di nodeDwarves:
   *   ╔═╦═════╦═╗
   *   ║░║     ║░║
   *   ╚═╩═════╩═╝
   * Restituisce l'area interna utilizzabile.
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

  /** La griglia come stringa ANSI, cambiando colore solo quando serve. */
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

  private sgr(base: 38 | 48, rgb: Rgb): string {
    return this.mode === 'truecolor' ? `\x1b[${base};2;${rgb[0]};${rgb[1]};${rgb[2]}m` : `\x1b[${base};5;${rgbTo256(rgb)}m`;
  }
}

/** Colore per un valore con segno (caldo positivo, freddo negativo), come nel browser. */
export function signedRgb(value: number, max: number): Rgb {
  const t = max > 0 ? Math.min(1, Math.abs(value) / max) : 0;
  const base: Rgb = [70, 62, 56];
  const target: Rgb = value >= 0 ? [240, 132, 74] : [90, 156, 240];
  return [0, 1, 2].map((i) => Math.round(base[i]! + (target[i]! - base[i]!) * t)) as unknown as Rgb;
}
