/**
 * Misure di comportamento, per capire *cosa* ha imparato un nano oltre al
 * numero della fitness (criterio della fase 2: "va verso l'oro in modo
 * intenzionale"; fase 4: di cosa muore).
 */

import type { Brain } from '../agent/brain.ts';
import { sensorLayout } from '../agent/sensors.ts';
import { DEFAULT_SIM_CONFIG, type SimConfig } from '../config.ts';
import type { GeneratedMap } from '../world/mapgen.ts';
import type { DeathCause } from '../world/world.ts';
import { ACTION_DELTAS } from '../world/world.ts';
import { evaluateBrain, Match } from './evaluate.ts';

export interface GoldSeeking {
  /** Tick in cui il nano sentiva dell'oro entro il raggio. */
  readonly ticksWithGold: number;
  /** Tra quei tick, quante volte l'azione andava verso l'oro (riduce la distanza di Manhattan). */
  readonly towardGold: number;
  /** towardGold / ticksWithGold. Un nano a caso con 5 azioni sta intorno a 0.3–0.4. */
  readonly rate: number;
}

export function goldSeeking(brain: Brain, maps: readonly GeneratedMap[], config: SimConfig = DEFAULT_SIM_CONFIG): GoldSeeking {
  const layout = sensorLayout(config.sensors);
  const radius = config.sensors.GOLD_SENSE_RADIUS;
  let ticksWithGold = 0;
  let towardGold = 0;
  for (const map of maps) {
    const match = new Match(map, [brain], config);
    while (match.step()) {
      const record = match.last[0];
      if (!record || record.tick !== match.world.tick - 1) {
        continue;
      }
      const gx = record.decision.input[layout.goldDx] as number;
      const gy = record.decision.input[layout.goldDy] as number;
      if (gx === 0 && gy === 0) {
        continue;
      }
      ticksWithGold += 1;
      const d = ACTION_DELTAS[record.decision.action];
      const before = Math.abs(gx) + Math.abs(gy);
      const after = Math.abs(gx - d.x / radius) + Math.abs(gy - d.y / radius);
      if (after < before - 1e-9) {
        towardGold += 1;
      }
    }
  }
  return { ticksWithGold, towardGold, rate: ticksWithGold === 0 ? 0 : towardGold / ticksWithGold };
}

export interface BehaviorReport {
  readonly fitness: number;
  readonly gold: number;
  readonly ticksAlive: number;
  readonly mushrooms: number;
  readonly towardGold: number;
  /** Frazione delle partite finite per ogni causa (null = vivo a MAX_TICKS). */
  readonly deaths: Readonly<Record<DeathCause | 'vivo', number>>;
}

/** Riassunto del comportamento di un cervello che gioca da solo su un insieme di mappe. */
export function behaviorReport(brain: Brain, maps: readonly GeneratedMap[], config: SimConfig = DEFAULT_SIM_CONFIG): BehaviorReport {
  const evaluation = evaluateBrain(brain, maps, config);
  const n = Math.max(1, evaluation.perMap.length);
  const mean = (f: (m: (typeof evaluation.perMap)[number]) => number): number =>
    evaluation.perMap.reduce((s, m) => s + f(m), 0) / n;
  const deaths = { energia: 0, annegato: 0, crollo: 0, vivo: 0 };
  for (const m of evaluation.perMap) {
    deaths[m.deathCause ?? 'vivo'] += 1 / n;
  }
  return {
    fitness: evaluation.fitness,
    gold: mean((m) => m.gold),
    ticksAlive: mean((m) => m.ticksAlive),
    mushrooms: mean((m) => m.mushrooms),
    towardGold: goldSeeking(brain, maps, config).rate,
    deaths,
  };
}

export function formatReport(label: string, r: BehaviorReport): string {
  const pct = (v: number): string => `${Math.round(v * 100)}%`;
  return (
    `${label}: fitness ${r.fitness.toFixed(2)}, oro ${r.gold.toFixed(2)}/mappa, vita ${r.ticksAlive.toFixed(0)} tick, ` +
    `funghi ${r.mushrooms.toFixed(1)}, verso l'oro ${pct(r.towardGold)} · morti: energia ${pct(r.deaths.energia)}, ` +
    `annegati ${pct(r.deaths.annegato)}, crolli ${pct(r.deaths.crollo)}, vivi ${pct(r.deaths.vivo)}`
  );
}
