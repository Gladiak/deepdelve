/**
 * Evolution in a Node worker_thread, for the terminal interface:
 * same logic and same messages as the browser's Web Worker.
 */

import { parentPort } from 'node:worker_threads';
import { createEvolutionHost } from '../sim/evolutionHost.ts';
import type { WorkerRequest } from '../sim/protocol.ts';

if (!parentPort) {
  throw new Error('evolveWorker.ts must be started as a worker_thread');
}
const port = parentPort;
const handle = createEvolutionHost((message) => port.postMessage(message));
port.on('message', (message: WorkerRequest) => handle(message));
