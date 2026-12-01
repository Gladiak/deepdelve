/**
 * The background evolution "engine", independent of where it runs: a Web
 * Worker in the browser (`worker.ts`) or a Node worker_thread for the terminal
 * (`../tui/evolveWorker.ts`). It receives the messages of `protocol.ts` and
 * answers with `post`.
 *
 * Between generations it yields control (setTimeout 0) so it can receive a
 * `stop` or `init` message.
 */

import { scenarioConfig } from '../config.ts';
import { Population } from '../evo/population.ts';
import { NeatPopulation } from '../neat/population.ts';
import type { TopGenome, WorkerRequest, WorkerResponse } from './protocol.ts';

export function createEvolutionHost(post: (message: WorkerResponse) => void): (message: WorkerRequest) => void {
  let population: Population | NeatPopulation | null = null;
  /** Every `run`, `stop` or `init` bumps the token: a loop holding an old token stops. */
  let token = 0;

  const yieldToMessages = (): Promise<void> => new Promise((resolve) => setTimeout(resolve, 0));

  async function run(generations: number, topCount: number): Promise<void> {
    const pop = population;
    if (!pop) {
      return;
    }
    token += 1;
    const myToken = token;
    let last: ReturnType<Population['step']> | ReturnType<NeatPopulation['step']> | null = null;
    try {
      for (let g = 0; g < generations && myToken === token; g += 1) {
        last = pop.step();
        post({ type: 'generation', stats: last.stats });
        await yieldToMessages();
      }
      // after an `init` the population has changed: the old results no longer matter
      if (last && pop === population) {
        post({
          type: 'done',
          stats: last.stats,
          top: last.ranked.slice(0, topCount).map(
            (ind): TopGenome =>
              ind.genome instanceof Float64Array
                ? { kind: 'mlp', genome: Array.from(ind.genome), fitness: ind.fitness }
                : { kind: 'neat', neat: ind.genome, fitness: ind.fitness },
          ),
          stopped: myToken !== token,
        });
      }
    } catch (error) {
      post({ type: 'error', message: error instanceof Error ? error.message : String(error) });
    }
  }


  return (message) => {
    switch (message.type) {
      case 'init':
        token += 1;
        population =
          message.algorithm === 'neat'
            ? new NeatPopulation(message.runSeed, scenarioConfig(message.scenario))
            : new Population(message.runSeed, scenarioConfig(message.scenario));
        post({ type: 'ready', runSeed: message.runSeed, scenario: message.scenario });
        break;
      case 'run':
        void run(message.generations, message.topCount);
        break;
      case 'stop':
        token += 1;
        break;
    }
  };
}
