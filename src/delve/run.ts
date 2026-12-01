/**
 * A run in the infinite mine: one or more dwarves on a variant of a level,
 * advanced one tick at a time (DESIGN.md §11.3).
 *
 * It is the lab's `Match` with three differences: the senses are the fixed
 * ones of the infinite mine (§11.8), the run also ends when the dwarves reach
 * the ladder, and for each dwarf we remember how close it got to the ladder
 * (the part of the fitness for those who don't make it, §11.5).
 */

import { MlpBrain, type Brain, type Decision } from '../agent/brain.ts';
import type { WorldConfig } from '../config.ts';
import { decode, type NetworkShape } from '../nn/network.ts';
import { createWorld, isActive, isOver, stepWorld, type DeathCause, type Dwarf, type Outcome, type World } from '../world/world.ts';
import type { Level } from './levels.ts';
import { DELVE_LABELS, readDelveSensors, senseRadius, type Senses } from './senses.ts';

/** Fitness weights on the levels (§11.5). */
export const DELVE_FITNESS = {
  /** Reward for reaching the ladder. */
  LADDER: 100,
  /** Per point of energy left on arrival: arriving sooner and spending less is worth more. */
  SPEED: 0.5,
  /** Up to this much for those who don't arrive, in proportion to how close they got. */
  APPROACH: 50,
  GOLD: 5,
  /** Per new cell visited: the ladder has to be searched for, and explorers find it more often. */
  EXPLORE: 0.2,
} as const;

export interface RunResult {
  readonly arrived: boolean;
  readonly energyLeft: number;
  readonly gold: number;
  readonly ticks: number;
  readonly deathCause: DeathCause | null;
  /** How close it got to the ladder, from 0 (start) to 1 (arrived). */
  readonly progress: number;
  readonly fitness: number;
}

export interface RunTick {
  readonly tick: number;
  readonly decision: Decision;
  readonly outcome: Outcome;
}

/** The brain of an infinite-mine dwarf from a genome and its shape. */
export function delveBrain(genome: ArrayLike<number>, shape: NetworkShape): MlpBrain {
  return new MlpBrain(decode(genome, shape), 'none', DELVE_LABELS);
}

export class DelveRun {
  readonly level: Level;
  readonly world: World;
  readonly brains: readonly Brain[];
  readonly senses: Senses;
  readonly radius: number;
  /** Minimum energy still needed to reach the ladder, reached by each dwarf. */
  private readonly bestCost: number[];
  readonly last: Array<RunTick | null>;

  constructor(level: Level, brains: readonly Brain[], senses: Senses, world: WorldConfig = level.params.world) {
    this.level = level;
    this.brains = brains;
    this.senses = senses;
    this.radius = senseRadius(level.params, senses);
    this.world = createWorld(level.map, brains.length, world);
    this.bestCost = brains.map(() => level.startCost);
    this.last = brains.map(() => null);
    for (const brain of brains) brain.reset();
  }

  get done(): boolean {
    return isOver(this.world);
  }

  dwarf(index = 0): Dwarf {
    return this.world.dwarves[index]!;
  }

  step(): boolean {
    if (this.done) return false;
    const tick = this.world.tick;
    const decisions = this.world.dwarves.map((dwarf, i) =>
      isActive(dwarf) ? this.brains[i]!.think(readDelveSensors(this.world, dwarf, this.level.ladder, this.radius, this.senses)) : null,
    );
    const outcomes = stepWorld(
      this.world,
      decisions.map((d) => d?.action ?? 'IDLE'),
    );
    const width = this.world.grid.width;
    this.world.dwarves.forEach((dwarf, i) => {
      const decision = decisions[i];
      if (decision) this.last[i] = { tick, decision, outcome: outcomes[i] ?? 'dead' };
      const cost = dwarf.escaped ? 0 : this.level.costToLadder[dwarf.y * width + dwarf.x]!;
      if (cost < this.bestCost[i]!) this.bestCost[i] = cost;
    });
    return true;
  }

  run(): void {
    while (this.step()) {
      // keep going
    }
  }

  result(index = 0): RunResult {
    const dwarf = this.dwarf(index);
    const start = this.level.startCost;
    const progress = dwarf.escaped ? 1 : start > 0 ? Math.min(1, Math.max(0, (start - this.bestCost[index]!) / start)) : 0;
    const energyLeft = dwarf.escaped ? dwarf.energy : 0;
    const fitness =
      (dwarf.escaped ? DELVE_FITNESS.LADDER + DELVE_FITNESS.SPEED * energyLeft : DELVE_FITNESS.APPROACH * progress) +
      DELVE_FITNESS.GOLD * dwarf.gold +
      DELVE_FITNESS.EXPLORE * dwarf.uniqueVisited;
    return {
      arrived: dwarf.escaped,
      energyLeft,
      gold: dwarf.gold,
      ticks: dwarf.ticksAlive,
      deathCause: dwarf.deathCause,
      progress,
      fitness,
    };
  }
}
