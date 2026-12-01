/**
 * Misure di comportamento, per capire *cosa* ha imparato un nano oltre al
 * numero della fitness (criterio della fase 2: "va verso l'oro in modo
 * intenzionale").
 */

import { GOLD_DX_INPUT, GOLD_DY_INPUT } from '../agent/sensors.ts';
import { DEFAULT_SIM_CONFIG, type SimConfig } from '../config.ts';
import { decode } from '../nn/network.ts';
import type { GeneratedMap } from '../world/mapgen.ts';
import { ACTION_DELTAS } from '../world/world.ts';
import { Episode } from './evaluate.ts';

export interface GoldSeeking {
  /** Tick in cui il nano sentiva dell'oro entro il raggio. */
  readonly ticksWithGold: number;
  /** Tra quei tick, quante volte l'azione andava verso l'oro (riduce la distanza di Manhattan). */
  readonly towardGold: number;
  /** towardGold / ticksWithGold. Un nano a caso con 5 azioni sta intorno a 0.3–0.4. */
  readonly rate: number;
}

export function goldSeeking(
  genome: ArrayLike<number>,
  maps: readonly GeneratedMap[],
  config: SimConfig = DEFAULT_SIM_CONFIG,
): GoldSeeking {
  const brain = decode(genome, config.brain);
  let ticksWithGold = 0;
  let towardGold = 0;
  for (const map of maps) {
    const episode = new Episode(brain, map, config);
    for (let record = episode.step(); record; record = episode.step()) {
      const gx = record.input[GOLD_DX_INPUT] as number;
      const gy = record.input[GOLD_DY_INPUT] as number;
      if (gx === 0 && gy === 0) {
        continue;
      }
      ticksWithGold += 1;
      const d = ACTION_DELTAS[record.decision.action];
      const before = Math.abs(gx) + Math.abs(gy);
      const radius = config.sensors.GOLD_SENSE_RADIUS;
      const after = Math.abs(gx - d.x / radius) + Math.abs(gy - d.y / radius);
      if (after < before - 1e-9) {
        towardGold += 1;
      }
    }
  }
  return { ticksWithGold, towardGold, rate: ticksWithGold === 0 ? 0 : towardGold / ticksWithGold };
}
