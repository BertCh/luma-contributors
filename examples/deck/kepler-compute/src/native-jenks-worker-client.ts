// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  computeNativeJenksBreaks,
  type JenksWorkerRequest,
  type NativeJenksWorkerResponse,
  type NativeNaturalBreaks,
  type TiledJenksWorkerMessage
} from './native-jenks-breaks';

type JenksWorkerOptions = {
  signal?: AbortSignal;
  /** Transfer a whole ArrayBuffer in browsers. Native defaults to true; tiled exact borrows. */
  transferValues?: boolean;
};

/** Dispatches one request per module worker. Native Jenks also supports an in-place fallback. */
export async function computeJenksBreaksInWorker(
  request: JenksWorkerRequest,
  loadNaturalBreaks?: () => Promise<NativeNaturalBreaks>,
  options: JenksWorkerOptions = {}
): Promise<number[]> {
  const {signal} = options;
  signal?.throwIfAborted();
  const {method, values, classCount} = request;
  const transferValues = options.transferValues ?? method !== 'tiled-exact';
  const sourceBuffer = values.buffer;
  const ownedValues =
    typeof Worker !== 'undefined' &&
    transferValues &&
    sourceBuffer instanceof ArrayBuffer &&
    values.byteOffset === 0 &&
    values.byteLength === sourceBuffer.byteLength
      ? new Float32Array(sourceBuffer)
      : new Float32Array(values);
  const workerRequest: JenksWorkerRequest =
    method === 'tiled-exact'
      ? {method, values: ownedValues, classCount}
      : {values: ownedValues, classCount};
  let worker: Worker | undefined;
  let onAbort: (() => void) | undefined;
  try {
    const response = await new Promise<NativeJenksWorkerResponse>((resolve, reject) => {
      onAbort = () => {
        if (method === 'tiled-exact' && worker) {
          // Keep the job alive until its terminal response acknowledges GPU retirement.
          try {
            worker.postMessage({cancel: true} satisfies TiledJenksWorkerMessage);
          } catch (error) {
            reject(error);
          }
        } else {
          reject(signal?.reason);
        }
      };
      signal?.addEventListener('abort', onAbort, {once: true});
      if (typeof Worker !== 'undefined') {
        // Keep the native worker's pinned Kepler import out of the WebGPU worker.
        worker =
          method === 'tiled-exact'
            ? new Worker(new URL('./tiled-jenks.worker.ts', import.meta.url), {type: 'module'})
            : new Worker(new URL('./native-jenks.worker.ts', import.meta.url), {type: 'module'});
        worker.onmessage = event => resolve(event.data as NativeJenksWorkerResponse);
        worker.onerror = event => reject(new Error(event.message || 'Jenks worker failed'));
        worker.onmessageerror = () =>
          reject(new Error('Jenks worker response could not be decoded'));
        worker.postMessage(workerRequest, [ownedValues.buffer]);
        return;
      }
      if (workerRequest.method === 'tiled-exact') {
        reject(new Error('tiled-jenks requires a WebGPU-capable module worker'));
        return;
      }
      if (!loadNaturalBreaks) {
        reject(new Error('native-jenks requires a native naturalBreaks fallback without Worker'));
        return;
      }
      void loadNaturalBreaks()
        .then(naturalBreaks => {
          signal?.throwIfAborted();
          return computeNativeJenksBreaks(workerRequest, naturalBreaks);
        })
        .then(resolve, reject);
    });
    signal?.throwIfAborted();
    if ('error' in response) throw new Error(response.error);
    return response.breaks;
  } finally {
    if (onAbort) signal?.removeEventListener('abort', onAbort);
    worker?.terminate();
  }
}
