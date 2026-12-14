// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {restoreWorkerInput, type WorkerInput} from './cpu/worker-input';
import {cpuEngines} from './cpu';
import {loadNativeCpuTool} from './cpu/native';

self.onmessage = async ({data}: {data: {id: string; input: WorkerInput}}) => {
  try {
    const implementation = Object.hasOwn(cpuEngines, data.id)
      ? cpuEngines[data.id]
      : await loadNativeCpuTool(data.id);
    if (!implementation) throw new Error('Unknown CPU worker operation.');
    const dataset = await implementation.run({
      ...restoreWorkerInput(data.input),
      engine: 'CPU',
      signal: new AbortController().signal,
      progress: (fraction, message) => self.postMessage({type: 'progress', fraction, message})
    });
    const {offsets, neighbors, weights} = dataset.spatialWeights ?? {};
    const transfer = new Set<ArrayBuffer>();
    for (const column of [offsets, neighbors, weights]) {
      if (ArrayBuffer.isView(column) && column.buffer instanceof ArrayBuffer)
        transfer.add(column.buffer);
    }
    self.postMessage({type: 'result', dataset}, {transfer: [...transfer]});
  } catch (error) {
    self.postMessage({
      type: 'error',
      message: error instanceof Error ? error.message : String(error)
    });
  }
};
