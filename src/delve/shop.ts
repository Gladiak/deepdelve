/**
 * The shop of the infinite mine (DESIGN.md §11.6).
 *
 * The gold the clan collects is spent to help evolution: new senses, a
 * bigger brain, more dwarves, tools. No purchase makes a dwarf skilled on its
 * own: it gives the network something more to learn to use, or evolution more
 * material to work with.
 *
 * Prices grow with each purchase of the same item (price · growth^n).
 */

import type { WorldConfig } from '../config.ts';
import type { Senses } from './senses.ts';

export interface Upgrades {
  readonly memory: boolean;
  readonly echo: boolean;
  readonly radius: number;
  readonly waterSmell: boolean;
  readonly lantern: boolean;
  readonly canary: boolean;
  readonly neurons: number;
  readonly layers: number;
  readonly clan: number;
  readonly maps: number;
  readonly pickaxe: number;
  readonly rations: number;
}

export const NO_UPGRADES: Upgrades = {
  memory: false,
  echo: false,
  radius: 0,
  waterSmell: false,
  lantern: false,
  canary: false,
  neurons: 0,
  layers: 0,
  clan: 0,
  maps: 0,
  pickaxe: 0,
  rations: 0,
};

export type ItemId = keyof Upgrades;
export type Category = 'senses' | 'brain' | 'clan' | 'tools';

export interface ShopItem {
  readonly id: ItemId;
  readonly category: Category;
  readonly name: string;
  readonly description: string;
  /** How many times it can be bought. */
  readonly max: number;
  readonly basePrice: number;
  readonly growth: number;
  /** Level from which the item really helps (before that it can be bought, but doesn't help). */
  readonly usefulFrom: number;
}

export const SHOP: readonly ShopItem[] = [
  { id: 'memory', category: 'senses', name: 'memory', description: 'they remember the previous action: less back and forth', max: 1, basePrice: 80, growth: 1, usefulFrom: 1 },
  { id: 'echo', category: 'senses', name: 'echo', description: 'they sense how much free space there is in each direction', max: 1, basePrice: 150, growth: 1, usefulFrom: 1 },
  { id: 'radius', category: 'senses', name: 'keen nose', description: 'gold, mushrooms and hazards are sensed 2 cells farther', max: 3, basePrice: 120, growth: 2, usefulFrom: 1 },
  { id: 'waterSmell', category: 'senses', name: 'water sense', description: 'the direction of the nearest water', max: 1, basePrice: 200, growth: 1, usefulFrom: 7 },
  { id: 'lantern', category: 'senses', name: 'lantern', description: 'in the dark the senses shrink only half as much', max: 1, basePrice: 600, growth: 1, usefulFrom: 13 },
  { id: 'canary', category: 'senses', name: 'canary', description: 'they sense gas: where it is and whether they are in it', max: 1, basePrice: 1200, growth: 1, usefulFrom: 16 },
  { id: 'neurons', category: 'brain', name: '+4 neurons', description: 'more capacity; the new neurons start switched off', max: 5, basePrice: 150, growth: 1.8, usefulFrom: 1 },
  { id: 'layers', category: 'brain', name: 'second layer', description: 'more capacity to combine what they sense', max: 1, basePrice: 900, growth: 1, usefulFrom: 10 },
  { id: 'clan', category: 'clan', name: '+20 dwarves', description: 'a bigger clan: evolution finds more', max: 5, basePrice: 200, growth: 1.7, usefulFrom: 1 },
  { id: 'maps', category: 'clan', name: '+1 training map', description: 'each dwarf trains on one more variant: less luck', max: 3, basePrice: 250, growth: 2, usefulFrom: 1 },
  { id: 'pickaxe', category: 'tools', name: 'pickaxe', description: 'digging costs 20% less', max: 2, basePrice: 300, growth: 2.5, usefulFrom: 1 },
  { id: 'rations', category: 'tools', name: 'rations', description: '+20 starting energy', max: 3, basePrice: 180, growth: 2, usefulFrom: 1 },
];

export function shopItem(id: ItemId): ShopItem {
  const item = SHOP.find((i) => i.id === id);
  if (!item) throw new Error(`Unknown item: ${String(id)}`);
  return item;
}

/** How many times the item has already been bought. */
export function owned(upgrades: Upgrades, id: ItemId): number {
  const value = upgrades[id];
  return typeof value === 'boolean' ? (value ? 1 : 0) : value;
}

/** Price of the next purchase, or null if it is already maxed out. */
export function price(upgrades: Upgrades, id: ItemId): number | null {
  const item = shopItem(id);
  const n = owned(upgrades, id);
  return n >= item.max ? null : Math.round(item.basePrice * item.growth ** n);
}

/** The upgrades with one more purchase of `id`. */
export function withPurchase(upgrades: Upgrades, id: ItemId): Upgrades {
  const value = upgrades[id];
  return { ...upgrades, [id]: typeof value === 'boolean' ? true : value + 1 };
}

export function sensesOf(upgrades: Upgrades): Senses {
  return {
    waterSmell: upgrades.waterSmell,
    canary: upgrades.canary,
    echo: upgrades.echo,
    memory: upgrades.memory,
    radiusBonus: 2 * upgrades.radius,
    lantern: upgrades.lantern,
  };
}

/** The world rules with the tools: pickaxe and rations. */
export function worldWith(world: WorldConfig, upgrades: Upgrades): WorldConfig {
  if (upgrades.pickaxe === 0 && upgrades.rations === 0) return world;
  const dig = 1 - 0.2 * upgrades.pickaxe;
  return {
    ...world,
    START_ENERGY: world.START_ENERGY + 20 * upgrades.rations,
    DIG_COST: {
      DIRT: world.DIG_COST.DIRT * dig,
      ROCK: world.DIG_COST.ROCK * dig,
      GOLD: world.DIG_COST.GOLD * dig,
      UNSTABLE: world.DIG_COST.UNSTABLE * dig,
    },
  };
}
