/**
 * Evolution Web Worker: evaluates and breeds the population off the page's
 * thread, so the UI stays smooth even in turbo mode.
 * The logic lives in `evolutionHost.ts`, shared with the terminal.
 */

import { createEvolutionHost } from './evolutionHost.ts';
import type { WorkerRequest, WorkerResponse } from './protocol.ts';

interface WorkerScope {
  postMessage(message: WorkerResponse): void;
  onmessage: ((event: MessageEvent<WorkerRequest>) => void) | null;
}

const scope = self as unknown as WorkerScope;
const handle = createEvolutionHost((message) => scope.postMessage(message));
scope.onmessage = (event) => handle(event.data);
