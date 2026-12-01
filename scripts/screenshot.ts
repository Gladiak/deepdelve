/**
 * A screenshot of the terminal game as an SVG image (for the README).
 *
 *   npm run screenshot -- --save saves/clan.json --out docs/screenshot.svg
 *   npm run screenshot -- --lab --out docs/lab.svg
 *
 * It takes the same one-screen snapshot as `npm start -- --snapshot`
 * (24-bit colours), reads the ANSI escape codes back into a grid of cells and
 * writes every character at its own column, so the grid stays aligned
 * whatever monospace font the viewer has.
 */

import { writeFileSync } from 'node:fs';
import { parseArgs } from 'node:util';
import { loadClan } from '../src/delve/save.ts';
import { TerminalApp } from '../src/tui/app.ts';
import { DelveApp } from '../src/tui/delveApp.ts';

const { values } = parseArgs({
  options: {
    save: { type: 'string' },
    lab: { type: 'boolean', default: false },
    out: { type: 'string', default: 'docs/screenshot.svg' },
    width: { type: 'string', default: '132' },
    height: { type: 'string', default: '34' },
    ticks: { type: 'string', default: '40' },
    seed: { type: 'string', default: '1' },
  },
});

const width = Number(values.width);
const height = Number(values.height);
const ansi = values.lab
  ? new TerminalApp({ scenario: 'deep', mode: 'champion', algorithm: 'mlp', runSeed: 1, mapSeed: Number(values.seed), colorMode: 'truecolor' }).snapshot(
      Number(values.ticks),
      width,
      height,
    )
  : new DelveApp({ savePath: values.save ?? '', seed: Number(values.seed), fresh: !values.save, colorMode: 'truecolor' }).snapshot(
      values.save ? 0 : 20,
      Number(values.ticks),
      width,
      height,
      values.save ? loadClan(values.save) : null,
    );

interface Cell {
  ch: string;
  fg: string;
  bold: boolean;
}

const DEFAULT_FG = '#d6cec2';
const BACKGROUND = '#100d0c';

/** ANSI → rows of cells (only what Screen.render() writes: reset, bold, 24-bit foreground). */
function parse(text: string): Cell[][] {
  const rows: Cell[][] = [];
  for (const line of text.split('\r\n')) {
    const row: Cell[] = [];
    let fg = DEFAULT_FG;
    let bold = false;
    for (let i = 0; i < line.length; ) {
      const match = /^\x1b\[([0-9;?]*)([A-Za-z])/.exec(line.slice(i));
      if (match) {
        i += match[0].length;
        if (match[2] !== 'm') continue;
        const p = match[1]!.split(';').map(Number);
        for (let k = 0; k < p.length; k += 1) {
          if (p[k] === 0) {
            fg = DEFAULT_FG;
            bold = false;
          } else if (p[k] === 1) bold = true;
          else if (p[k] === 38 && p[k + 1] === 2) {
            fg = `rgb(${p[k + 2]},${p[k + 3]},${p[k + 4]})`;
            k += 4;
          } else if (p[k] === 48 && p[k + 1] === 2) k += 4; // backgrounds: the screen uses only the dark one
        }
        continue;
      }
      const ch = String.fromCodePoint(line.codePointAt(i)!);
      row.push({ ch, fg, bold });
      i += ch.length;
    }
    rows.push(row);
  }
  return rows;
}

const escape = (ch: string): string => (ch === '<' ? '&lt;' : ch === '>' ? '&gt;' : ch === '&' ? '&amp;' : ch);

const CELL_W = 8.4;
const CELL_H = 17;
const PAD = 14;
const rows = parse(ansi);
const cols = Math.max(...rows.map((r) => r.length));
const parts: string[] = [];
rows.forEach((row, y) => {
  // one <text> per run of cells with the same style; every character gets its own x
  let start = 0;
  while (start < row.length) {
    const style = row[start]!;
    let end = start;
    while (end < row.length && row[end]!.fg === style.fg && row[end]!.bold === style.bold) end += 1;
    const run = row.slice(start, end);
    if (run.some((c) => c.ch !== ' ')) {
      const xs = run.map((_, i) => (PAD + (start + i) * CELL_W).toFixed(1)).join(' ');
      parts.push(
        `<text x="${xs}" y="${(PAD + (y + 0.8) * CELL_H).toFixed(1)}" fill="${style.fg}"${style.bold ? ' font-weight="bold"' : ''}>${run.map((c) => escape(c.ch)).join('')}</text>`,
      );
    }
    start = end;
  }
});

const svgW = Math.ceil(PAD * 2 + cols * CELL_W);
const svgH = Math.ceil(PAD * 2 + rows.length * CELL_H);
const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="${svgW}" height="${svgH}" viewBox="0 0 ${svgW} ${svgH}">
<rect width="100%" height="100%" rx="8" fill="${BACKGROUND}"/>
<g font-family="Menlo, 'DejaVu Sans Mono', Consolas, 'Liberation Mono', monospace" font-size="14" xml:space="preserve">
${parts.join('\n')}
</g>
</svg>
`;
writeFileSync(values.out, svg);
console.log(`${values.out}: ${cols}×${rows.length} cells, ${(svg.length / 1024).toFixed(0)} KB`);
