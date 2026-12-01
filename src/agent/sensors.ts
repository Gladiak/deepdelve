/**
 * Sensori: trasformano ciò che il nano "vede" in un vettore di numeri,
 * l'input della sua rete (DESIGN.md §4.1).
 *
 *   [0..31]  8 celle vicine × one-hot su 4 categorie (vuoto, scavabile, oro, fungo)
 *            bedrock = tutti zeri
 *   [32]     energia residua / START_ENERGY, troncata a 1
 *   [33..34] direzione dell'oro più vicino entro R: (dx / R, dy / R), oppure (0, 0)
 */

import { INPUT_SIZE, SENSORS, type SensorConfig } from '../config.ts';
import { getTile, type Grid, type Point } from '../world/grid.ts';
import { SENSE_CATEGORIES, senseCategory, Tile } from '../world/tiles.ts';
import type { Dwarf, World } from '../world/world.ts';

/** Vicini in senso orario partendo da nord (y cresce verso il basso). */
export const NEIGHBORS = [
  { dx: 0, dy: -1, label: 'N' },
  { dx: 1, dy: -1, label: 'NE' },
  { dx: 1, dy: 0, label: 'E' },
  { dx: 1, dy: 1, label: 'SE' },
  { dx: 0, dy: 1, label: 'S' },
  { dx: -1, dy: 1, label: 'SO' },
  { dx: -1, dy: 0, label: 'O' },
  { dx: -1, dy: -1, label: 'NO' },
] as const;

export const ENERGY_INPUT = NEIGHBORS.length * SENSE_CATEGORIES.length; // 32
export const GOLD_DX_INPUT = ENERGY_INPUT + 1; // 33
export const GOLD_DY_INPUT = ENERGY_INPUT + 2; // 34

/** Etichette leggibili degli input, nello stesso ordine del vettore (es. "N:oro"). */
export const INPUT_LABELS: readonly string[] = [
  ...NEIGHBORS.flatMap((n) => SENSE_CATEGORIES.map((c) => `${n.label}:${c}`)),
  'energia',
  'oro dx',
  'oro dy',
];

/** Legge i sensori del nano e restituisce il vettore di input della rete. */
export function readSensors(world: World, dwarf: Dwarf, config: SensorConfig = SENSORS): Float64Array {
  const input = new Float64Array(INPUT_SIZE);

  NEIGHBORS.forEach((n, i) => {
    const category = senseCategory(getTile(world.grid, dwarf.x + n.dx, dwarf.y + n.dy));
    if (category >= 0) {
      input[i * SENSE_CATEGORIES.length + category] = 1;
    }
  });

  input[ENERGY_INPUT] = Math.min(1, dwarf.energy / world.config.START_ENERGY);

  const radius = config.GOLD_SENSE_RADIUS;
  const gold = nearestGold(world.grid, dwarf, radius);
  if (gold) {
    input[GOLD_DX_INPUT] = (gold.x - dwarf.x) / radius;
    input[GOLD_DY_INPUT] = (gold.y - dwarf.y) / radius;
  }
  return input;
}

/**
 * Oro più vicino entro `radius` (distanza di Chebyshev: il quadrato di lato
 * 2R+1 centrato sul nano). Si cerca per anelli concentrici, dal più vicino;
 * nello stesso anello vince la distanza euclidea minore, poi l'ordine di
 * scansione (riga per riga): il risultato è deterministico.
 */
export function nearestGold(grid: Grid, from: Point, radius: number): Point | null {
  for (let r = 1; r <= radius; r += 1) {
    let best: Point | null = null;
    let bestDist = Infinity;
    for (let dy = -r; dy <= r; dy += 1) {
      for (let dx = -r; dx <= r; dx += 1) {
        if (Math.max(Math.abs(dx), Math.abs(dy)) !== r) {
          continue; // solo il bordo dell'anello r
        }
        if (getTile(grid, from.x + dx, from.y + dy) === Tile.GOLD) {
          const dist = dx * dx + dy * dy;
          if (dist < bestDist) {
            bestDist = dist;
            best = { x: from.x + dx, y: from.y + dy };
          }
        }
      }
    }
    if (best) {
      return best;
    }
  }
  return null;
}
