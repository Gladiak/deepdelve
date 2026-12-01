/**
 * The infinite-mine clan in a worker_thread (see `delve/host.ts`).
 */

import { parentPort } from 'node:worker_threads';
import { createDelveHost, type HostRequest } from '../delve/host.ts';

if (!parentPort) {
  throw new Error('delveWorker.ts must be started as a worker_thread');
}
const port = parentPort;
const handle = createDelveHost((message) => port.postMessage(message));
port.on('message', (message: HostRequest) => handle(message));
