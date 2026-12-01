import { describe, expect, it } from 'vitest';
import { chooseLayout, TerminalApp } from '../src/tui/app.ts';
import { drawMine } from '../src/tui/mine.ts';
import { rgbTo256, Screen } from '../src/tui/screen.ts';
import { createGrid, setTile } from '../src/world/grid.ts';
import { Tile } from '../src/world/tiles.ts';

const strip = (text: string): string => text.replace(/\x1b\[[0-9;?]*[a-zA-Z]/g, '');

describe('terminal', () => {
  it('picks the layout from the window size', () => {
    expect(chooseLayout(132, 34, 40, 30)).toEqual({ cellWidth: 2, framed: true, panelW: 42 });
    expect(chooseLayout(120, 30, 40, 30)).toEqual({ cellWidth: 2, framed: false, panelW: 38 });
    expect(chooseLayout(90, 30, 40, 30)).toEqual({ cellWidth: 1, framed: false, panelW: 44 });
    expect(chooseLayout(70, 30, 40, 30)).toBeNull();
    expect(chooseLayout(200, 25, 40, 30)).toBeNull();
  });

  it('converts colors to the 256-color palette', () => {
    expect(rgbTo256([0, 0, 0])).toBe(16);
    expect(rgbTo256([255, 255, 255])).toBe(231);
    expect(rgbTo256([255, 0, 0])).toBe(196);
  });

  it('the frame uses the nodeDwarves characters', () => {
    const screen = new Screen(12, 3, '256');
    screen.frame(0, 0, 12, 3, '', [100, 100, 100], [200, 200, 200]);
    expect(strip(screen.render()).split('\r\n')).toEqual(['╔═╦══════╦═╗', '║░║      ║░║', '╚═╩══════╩═╝']);
  });

  it('ghosts do not cover the rock of the mine shown', () => {
    const grid = createGrid(3, 1, Tile.ROCK);
    setTile(grid, 2, 0, Tile.EMPTY);
    const screen = new Screen(3, 1, 'truecolor');
    const ghost = { alive: true, selected: false, ghost: true, color: [1, 1, 1] as const };
    drawMine(screen, 0, 0, grid, [{ x: 0, y: 0, ...ghost }, { x: 2, y: 0, ...ghost }], {}, 1);
    expect(strip(screen.render())).toBe('##☻'); // not in the rock, yes in the tunnel
  });

  it('rewrites only the changed cells', () => {
    const before = new Screen(6, 2, 'truecolor');
    before.text(0, 0, 'abc', { fg: [1, 2, 3] });
    const after = new Screen(6, 2, 'truecolor');
    after.text(0, 0, 'abc', { fg: [1, 2, 3] });
    expect(after.renderDiff(before)).toBe(''); // nothing to do
    after.text(1, 1, 'Z', { fg: [9, 9, 9] });
    const out = after.renderDiff(before);
    expect(out).toContain('\x1b[2;2H'); // cursor on the changed cell
    expect(strip(out)).toBe('Z');
    expect(strip(after.renderDiff(null))).toHaveLength(12); // no previous screen: everything
  });

  it('draws a full Champion mode screen', () => {
    const app = new TerminalApp({ scenario: 'deep', mode: 'champion', algorithm: 'mlp', runSeed: 1, mapSeed: 1, colorMode: 'truecolor' });
    const text = strip(app.snapshot(20, 132, 34));
    const lines = text.split('\r\n');
    expect(lines).toHaveLength(34);
    expect(lines[0]).toContain('╔═╦');
    expect(text).toContain('☻');
    expect(text).toContain('≈'); // water in the Deep scenario
    expect(text).toContain('why');
  });
});
