import { describe, expect, it } from 'vitest';
import { Clan, CLAN_RULES } from '../src/delve/clan.ts';
import { decodeOutcome, encodeOutcome, OUTCOME_FIELDS, WorkerPool } from '../src/delve/pool.ts';
import type { RunResult } from '../src/delve/run.ts';
import { createDelveHost, type HostResponse } from '../src/delve/host.ts';
import { councilTurn, emptyKnowledge } from '../src/delve/council.ts';
import { loadClan } from '../src/delve/save.ts';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

describe('infinite mine: the worker pool', () => {
  it('an outcome survives the trip through shared memory', () => {
    const into = new Float64Array(OUTCOME_FIELDS * 2);
    const a: RunResult = { arrived: true, energyLeft: 12, gold: 3, ticks: 40, deathCause: null, progress: 1, fitness: 0.1 + 0.2 };
    const b: RunResult = { arrived: false, energyLeft: 0, gold: 0, ticks: 90, deathCause: 'drowned', progress: 0.4, fitness: -1e-300 };
    encodeOutcome(a, into, 0);
    encodeOutcome(b, into, OUTCOME_FIELDS);
    expect(decodeOutcome(into, 0)).toEqual({ fitness: 0.1 + 0.2, gold: 3, arrived: true, deathCause: null });
    expect(decodeOutcome(into, OUTCOME_FIELDS)).toEqual({ fitness: -1e-300, gold: 0, arrived: false, deathCause: 'drowned' });
  });

  for (const workers of [1, 3, 8]) {
    it(`${workers} worker(s) give the same generations as playing in this thread`, async () => {
      const pool = new WorkerPool(workers);
      try {
        const here = Clan.create(31);
        const there = Clan.create(31);
        // EXAM_EVERY + 1 generations: at least one exam and one generation without
        for (let i = 0; i <= CLAN_RULES.EXAM_EVERY; i += 1) {
          const a = here.step();
          const exam = there.scoreTraining(await pool.evaluate(there.trainingBatch()));
          const b = there.finishGeneration(exam ? await pool.evaluate(exam) : null);
          expect(b).toEqual(a);
        }
        expect(here.exam).not.toBeNull();
        expect(there.members.map((m) => Array.from(m.genome))).toEqual(here.members.map((m) => Array.from(m.genome)));
      } finally {
        await pool.close();
      }
    }, 60_000);
  }

  it('the game\'s clan thread with a pool saves the same clan as one replayed in a single thread', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'delve-pool-'));
    const path = join(dir, 'clan.json');
    const messages: HostResponse[] = [];
    const handle = createDelveHost((m) => messages.push(m));
    try {
      handle({ type: 'start', savePath: path, seed: 41, fresh: true, workers: 3 });
      handle({ type: 'turbo', on: true });
      const views = (): number => messages.filter((m) => m.type === 'view').length;
      while (views() < 12) await new Promise((r) => setTimeout(r, 20));
      // sent while a generation is probably waiting for the pool: queued, then saved between two generations
      handle({ type: 'save' });
      while (!messages.some((m) => m.type === 'saved')) await new Promise((r) => setTimeout(r, 5));
      handle({ type: 'stop' });
      expect(messages.some((m) => m.type === 'error')).toBe(false);

      const saved = loadClan(path)!;
      expect(saved.generation).toBeGreaterThan(5);
      // the host's loop, in one thread: generation, council, auto descent
      const replay = Clan.create(41);
      const knowledge = emptyKnowledge();
      while (replay.generation < saved.generation) {
        replay.step();
        councilTurn(replay, knowledge);
        if (replay.autoDescend && replay.gate().ready) replay.descend();
      }
      expect(saved.gold).toBe(replay.gold);
      expect(saved.upgrades).toEqual(replay.upgrades);
      expect(saved.members.map((m) => Array.from(m.genome))).toEqual(replay.members.map((m) => Array.from(m.genome)));
    } finally {
      handle({ type: 'stop' });
      rmSync(dir, { recursive: true });
    }
  }, 60_000);

  it('a failing game rejects the batch instead of hanging, and the pool refuses more work', async () => {
    const pool = new WorkerPool(2);
    try {
      const clan = Clan.create(5);
      const batch = clan.trainingBatch();
      const broken = { ...batch, genomes: [new Float64Array(3)] }; // too short for the network
      await expect(pool.evaluate(broken)).rejects.toThrow(/pool worker failed/);
      await expect(pool.evaluate(batch)).rejects.toThrow();
    } finally {
      await pool.close();
    }
  }, 30_000);
});
