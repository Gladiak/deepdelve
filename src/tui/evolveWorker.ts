/**
 * L'evoluzione in un worker_thread di Node, per l'interfaccia da terminale:
 * stessa logica e stessi messaggi del Web Worker del browser.
 */

import { parentPort } from 'node:worker_threads';
import { createEvolutionHost } from '../sim/evolutionHost.ts';
import type { WorkerRequest } from '../sim/protocol.ts';

if (!parentPort) {
  throw new Error('evolveWorker.ts va avviato come worker_thread');
}
const port = parentPort;
const handle = createEvolutionHost((message) => port.postMessage(message));
port.on('message', (message: WorkerRequest) => handle(message));
