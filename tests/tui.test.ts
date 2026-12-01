import { describe, expect, it } from 'vitest';
import { chooseLayout, TerminalApp } from '../src/tui/app.ts';
import { rgbTo256, Screen } from '../src/tui/screen.ts';

const strip = (text: string): string => text.replace(/\x1b\[[0-9;]*[a-zA-Z]/g, '');

describe('terminale', () => {
  it('sceglie il layout in base alla finestra', () => {
    expect(chooseLayout(132, 34, 40, 30)).toEqual({ cellWidth: 2, framed: true, panelW: 42 });
    expect(chooseLayout(120, 30, 40, 30)).toEqual({ cellWidth: 2, framed: false, panelW: 38 });
    expect(chooseLayout(90, 30, 40, 30)).toEqual({ cellWidth: 1, framed: false, panelW: 44 });
    expect(chooseLayout(70, 30, 40, 30)).toBeNull();
    expect(chooseLayout(200, 25, 40, 30)).toBeNull();
  });

  it('converte i colori nella palette a 256', () => {
    expect(rgbTo256([0, 0, 0])).toBe(16);
    expect(rgbTo256([255, 255, 255])).toBe(231);
    expect(rgbTo256([255, 0, 0])).toBe(196);
  });

  it('la cornice usa i caratteri di nodeDwarves', () => {
    const screen = new Screen(12, 3, '256');
    screen.frame(0, 0, 12, 3, '', [100, 100, 100], [200, 200, 200]);
    expect(strip(screen.render()).split('\r\n')).toEqual(['╔═╦══════╦═╗', '║░║      ║░║', '╚═╩══════╩═╝']);
  });

  it('disegna una schermata completa della modalità Campione', () => {
    const app = new TerminalApp({ scenario: 'deep', mode: 'champion', algorithm: 'mlp', runSeed: 1, mapSeed: 1, colorMode: 'truecolor' });
    const text = strip(app.snapshot(20, 132, 34));
    const lines = text.split('\r\n');
    expect(lines).toHaveLength(34);
    expect(lines[0]).toContain('╔═╦');
    expect(text).toContain('☻');
    expect(text).toContain('≈'); // acqua nel profondo
    expect(text).toContain('perché');
  });
});
