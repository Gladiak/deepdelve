/**
 * Web Worker dell'evoluzione: valuta e fa riprodurre la popolazione fuori
 * dal thread della pagina, così la UI resta fluida anche in modalità turbo.
 * La logica sta in `evolutionHost.ts`, condivisa con il terminale.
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
