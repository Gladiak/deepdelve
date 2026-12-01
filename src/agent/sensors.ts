/**
 * Sensori: trasformano ciò che il nano "vede" in un vettore di numeri,
 * l'input della sua rete (DESIGN.md §4.1).
 *
 * Scenario classico (35 input):
 *   [0..31]  8 celle vicine × one-hot su 4 categorie (vuoto, scavabile, oro, fungo)
 *            bedrock = tutti zeri
 *   [32]     energia residua / START_ENERGY, troncata a 1
 *   [33..34] direzione dell'oro più vicino entro R: (dx / R, dy / R), oppure (0, 0)
 *
 * Con FOOD_SENSE (fase 4) si aggiunge la direzione del fungo più vicino.
 * Con i pericoli (fase 4) le categorie diventano 6 (+ acqua, instabile) e si
 * aggiungono "in acqua" (tick in acqua / DROWN_TICKS) e "pericolo" (1 se il
 * nano è nell'area di un crollo in arrivo). Con DWARF_SENSE_RADIUS > 0 si
 * aggiunge "nani vicini". La memoria non è un sensore: la aggiunge il cervello.
 */

import { SENSORS, type SensorConfig, type ViewMode } from '../config.ts';
import { getTile, type Grid, type Point } from '../world/grid.ts';
import { isPassable, senseCategories, senseCategory, Tile } from '../world/tiles.ts';
import { inCollapseZone, type Dwarf, type World } from '../world/world.ts';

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

/** Celle osservate nelle viste a griglia, riga per riga, senza il centro. */
export function viewOffsets(view: ViewMode): ReadonlyArray<{ dx: number; dy: number; label: string }> {
  if (view === 'grid3' || view === 'rays') {
    return NEIGHBORS;
  }
  const cells: Array<{ dx: number; dy: number; label: string }> = [];
  for (let dy = -2; dy <= 2; dy += 1) {
    for (let dx = -2; dx <= 2; dx += 1) {
      if (dx !== 0 || dy !== 0) {
        cells.push({ dx, dy, label: `${dx},${dy}` });
      }
    }
  }
  return cells;
}

/** Categorie lungo un raggio: "libero" (spazio percorribile) + quelle diverse da "vuoto". */
function rayCategories(categories: readonly string[]): string[] {
  return ['libero', ...categories.filter((c) => c !== 'vuoto')];
}

/** Dove sta ogni input nel vettore: dipende dalla configurazione dei sensori. */
export interface SensorLayout {
  readonly size: number;
  readonly labels: readonly string[];
  readonly categories: readonly string[];
  readonly energy: number;
  readonly goldDx: number;
  readonly goldDy: number;
  /** -1 se l'input non c'è. */
  readonly foodDx: number;
  readonly foodDy: number;
  readonly water: number;
  readonly danger: number;
  readonly dwarves: number;
}

export function sensorLayout(config: SensorConfig = SENSORS): SensorLayout {
  const categories = senseCategories(config.HAZARDS);
  const labels =
    config.VIEW === 'rays'
      ? NEIGHBORS.flatMap((n) => rayCategories(categories).map((c) => `${n.label}→${c}`))
      : viewOffsets(config.VIEW).flatMap((n) => categories.map((c) => `${n.label}:${c}`));
  const energy = labels.push('energia') - 1;
  const goldDx = labels.push('oro dx') - 1;
  const goldDy = labels.push('oro dy') - 1;
  const foodDx = config.FOOD_SENSE ? labels.push('fungo dx') - 1 : -1;
  const foodDy = config.FOOD_SENSE ? labels.push('fungo dy') - 1 : -1;
  const water = config.HAZARDS ? labels.push('in acqua') - 1 : -1;
  const danger = config.HAZARDS ? labels.push('pericolo') - 1 : -1;
  const dwarves = config.DWARF_SENSE_RADIUS > 0 ? labels.push('nani vicini') - 1 : -1;
  return { size: labels.length, labels, categories, energy, goldDx, goldDy, foodDx, foodDy, water, danger, dwarves };
}

const layoutCache = new WeakMap<SensorConfig, SensorLayout>();

function cachedLayout(config: SensorConfig): SensorLayout {
  let layout = layoutCache.get(config);
  if (!layout) {
    layout = sensorLayout(config);
    layoutCache.set(config, layout);
  }
  return layout;
}

/** Etichette dello scenario classico (35 input). */
export const INPUT_LABELS: readonly string[] = sensorLayout(SENSORS).labels;
export const ENERGY_INPUT = sensorLayout(SENSORS).energy;
export const GOLD_DX_INPUT = sensorLayout(SENSORS).goldDx;
export const GOLD_DY_INPUT = sensorLayout(SENSORS).goldDy;

/** Legge i sensori del nano e restituisce il vettore di input (senza memoria). */
export function readSensors(world: World, dwarf: Dwarf, config: SensorConfig = SENSORS): Float64Array {
  const layout = cachedLayout(config);
  const input = new Float64Array(layout.size);
  const perCell = layout.categories.length;

  if (config.VIEW === 'rays') {
    readRays(world.grid, dwarf, config, layout.categories, input);
  } else {
    viewOffsets(config.VIEW).forEach((n, i) => {
      const category = senseCategory(getTile(world.grid, dwarf.x + n.dx, dwarf.y + n.dy), config.HAZARDS);
      if (category >= 0) {
        input[i * perCell + category] = 1;
      }
    });
  }

  input[layout.energy] = Math.min(1, dwarf.energy / world.config.START_ENERGY);

  const radius = config.GOLD_SENSE_RADIUS;
  const gold = nearestGold(world.grid, dwarf, radius);
  if (gold) {
    input[layout.goldDx] = (gold.x - dwarf.x) / radius;
    input[layout.goldDy] = (gold.y - dwarf.y) / radius;
  }

  if (layout.foodDx >= 0) {
    const food = nearestTile(world.grid, dwarf, radius, Tile.MUSHROOM);
    if (food) {
      input[layout.foodDx] = (food.x - dwarf.x) / radius;
      input[layout.foodDy] = (food.y - dwarf.y) / radius;
    }
  }
  if (layout.water >= 0) {
    input[layout.water] = Math.min(1, dwarf.waterTicks / Math.max(1, world.config.DROWN_TICKS));
  }
  if (layout.danger >= 0) {
    input[layout.danger] = inCollapseZone(world, dwarf) ? 1 : 0;
  }
  if (layout.dwarves >= 0) {
    const r = config.DWARF_SENSE_RADIUS;
    let near = 0;
    for (const other of world.dwarves) {
      if (other !== dwarf && other.alive && Math.max(Math.abs(other.x - dwarf.x), Math.abs(other.y - dwarf.y)) <= r) {
        near += 1;
      }
    }
    input[layout.dwarves] = Math.min(1, near / 3);
  }
  return input;
}

/**
 * Vista a raggi: per ognuna delle 8 direzioni, fino a RAY_LENGTH celle o al bedrock.
 *   libero        → celle percorribili consecutive dalla prima, / RAY_LENGTH
 *   ogni categoria → (R - d + 1) / R per la prima cella di quella categoria a distanza d
 *                    (1 se adiacente, 0 se non c'è); il raggio "vede attraverso" la
 *                    roccia, come il senso dell'oro
 */
function readRays(grid: Grid, from: Point, config: SensorConfig, categories: readonly string[], out: Float64Array): void {
  const R = config.RAY_LENGTH;
  const rayCats = rayCategories(categories);
  const perRay = rayCats.length;
  NEIGHBORS.forEach((n, i) => {
    const base = i * perRay;
    let free = 0;
    let blocked = false;
    for (let d = 1; d <= R; d += 1) {
      const tile = getTile(grid, from.x + n.dx * d, from.y + n.dy * d);
      if (tile === Tile.BEDROCK) {
        break;
      }
      if (!blocked && isPassable(tile)) {
        free += 1;
      } else {
        blocked = true;
      }
      const category = senseCategory(tile, config.HAZARDS);
      const name = categories[category];
      const slot = name === undefined || name === 'vuoto' ? -1 : rayCats.indexOf(name);
      if (slot > 0 && out[base + slot] === 0) {
        out[base + slot] = (R - d + 1) / R;
      }
    }
    out[base] = free / R;
  });
}

/**
 * Oro più vicino entro `radius` (distanza di Chebyshev: il quadrato di lato
 * 2R+1 centrato sul nano). Si cerca per anelli concentrici, dal più vicino;
 * nello stesso anello vince la distanza euclidea minore, poi l'ordine di
 * scansione (riga per riga): il risultato è deterministico.
 */
export function nearestGold(grid: Grid, from: Point, radius: number): Point | null {
  return nearestTile(grid, from, radius, Tile.GOLD);
}

/** Come `nearestGold`, per un tipo di cella qualsiasi. */
export function nearestTile(grid: Grid, from: Point, radius: number, tile: Tile): Point | null {
  for (let r = 1; r <= radius; r += 1) {
    let best: Point | null = null;
    let bestDist = Infinity;
    for (let dy = -r; dy <= r; dy += 1) {
      for (let dx = -r; dx <= r; dx += 1) {
        if (Math.max(Math.abs(dx), Math.abs(dy)) !== r) {
          continue; // solo il bordo dell'anello r
        }
        if (getTile(grid, from.x + dx, from.y + dy) === tile) {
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
