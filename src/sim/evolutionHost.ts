/**
 * Il "motore" dell'evoluzione in background, indipendente da dove gira:
 * un Web Worker nel browser (`worker.ts`) o un worker_thread di Node per il
 * terminale (`../tui/evolveWorker.ts`). Riceve i messaggi di `protocol.ts` e
 * risponde con `post`.
 *
 * Tra una generazione e l'altra cede il controllo (setTimeout 0) per poter
 * ricevere un eventuale messaggio `stop` o `init`.
 */

import { scenarioConfig } from '../config.ts';
import { Population } from '../evo/population.ts';
import { NeatPopulation } from '../neat/population.ts';
import type { TopGenome, WorkerRequest, WorkerResponse } from './protocol.ts';

export function createEvolutionHost(post: (message: WorkerResponse) => void): (message: WorkerRequest) => void {
  let population: Population | NeatPopulation | null = null;
  /** Ogni `run`, `stop` o `init` incrementa il token: un ciclo con un token vecchio si ferma. */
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
      // dopo un `init` la popolazione è cambiata: i risultati vecchi non interessano più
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
