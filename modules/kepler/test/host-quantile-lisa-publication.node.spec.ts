// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {AnalysisQuantileLisaOutputs} from '../../../examples/deck/kepler-compute/src/analysis-quantile-lisa-outputs';
import {AnalysisRuntime} from '../../../examples/deck/kepler-compute/src/analysis-runtime';
import {createNullWebGPUDevice} from '../../analysis/src/testing/gpu-contributor-test-utils';
import {KeplerComputeSession} from '../src/session/compute-session';

function readWords(words: Float32Array | Uint32Array) {
  const bytes = new Uint8Array(words.buffer);
  return {
    readAsync: async (offset = 0, length = bytes.length - offset) =>
      bytes.slice(offset, offset + length)
  };
}

function makeRuntime(mode: 'quantile-lisa-points' | 'local-moran-points'): AnalysisRuntime {
  const runtime = Object.create(AnalysisRuntime.prototype) as AnalysisRuntime;
  Object.defineProperty(runtime, 'weightsStore', {value: {getConsumer: () => undefined}});
  Object.assign(runtime, {
    encodedRecipe: {source: {datasetId: 'source', revision: 0}, operation: {kind: mode}},
    requestedSettings: {mode, population: 'all', column: 'value'},
    lease: {dataset: {rowCount: 2, value: {columns: {}}}},
    explorer: {isCurrent: true, currentRevision: 0},
    encodedRevision: 1,
    revision: 1,
    summaryRevision: -1,
    currentSummary: null,
    currentError: '',
    activeReads: new Set(),
    retiredPrograms: [],
    listeners: new Set(),
    requestUpdate() {},
    readbackBytes: 0,
    statistics: readWords(new Float32Array(16)),
    counts: readWords(new Uint32Array([1, 1])),
    resultValues: readWords(new Float32Array([0.25, NaN]))
  });
  return runtime;
}

test('Quantile LISA publishes tested rows with their population certificate and rejects status causes', async () => {
  const device = createNullWebGPUDevice();
  const session = new KeplerComputeSession({device, memoryBudgetBytes: 1024});
  const outputs = new AnalysisQuantileLisaOutputs(session, [2]);
  try {
    const graph = new GPUCommandGraph(device);
    const pseudoPValues = createTransientView(graph, 'pseudo-p-values', 'float32', 2);
    const {status, tested} = outputs.importToGraph(graph, pseudoPValues);
    expect(tested?.length).toBe(2);
    const diagnostics = outputs.diagnostics.slice(4);
    expect(diagnostics.map(buffer => buffer.byteLength)).toEqual([4, 4, 4, 4, 4]);
    for (const word of [
      'overflow',
      'weightsOverflow',
      'candidateOverflow',
      'invalidInput',
      'complete'
    ] as const)
      expect(status?.[word]?.length).toBe(1);

    const pointWeights = {
      diagnostics: [0, 12, 3].map(value => readWords(new Uint32Array([value]))),
      retain: () => () => {}
    };
    const partial = makeRuntime('quantile-lisa-points');
    Object.assign(partial, {quantileLisaOutputs: outputs, program: {pointWeights}});
    expect(partial.getTableColumns()).toBeUndefined();
    await partial.readSummary();
    expect(partial.summary?.quantileLisa).toMatchObject({
      overflow: 0,
      weightsOverflow: 0,
      candidateOverflow: 0,
      invalidInput: 0,
      complete: 0
    });
    expect(partial.summary?.pointWeights).toEqual({
      weightsOverflow: 0,
      weightsRequiredCount: 12,
      invalidCount: 3
    });
    expect(partial.getTableColumns()?.validity?.[partial.resultColumn]).toBe(outputs.tested);
    await expect(partial.readRow(0)).resolves.toMatchObject({value: 0.25});
    await expect(partial.readRow(1)).resolves.toBeNull();

    const certified = makeRuntime('quantile-lisa-points');
    Object.assign(certified, {quantileLisaOutputs: outputs});
    diagnostics[4].write(new Uint32Array([1]));
    await certified.readSummary();
    expect(certified.summary?.quantileLisa?.complete).toBe(1);
    diagnostics[4].write(new Uint32Array([0]));

    for (const [index, message] of [
      [0, /inference capacity/],
      [1, /weights are incomplete/],
      [2, /weights are incomplete/],
      [3, /permutation inputs are invalid/]
    ] as const) {
      const runtime = makeRuntime('quantile-lisa-points');
      Object.assign(runtime, {quantileLisaOutputs: outputs});
      diagnostics[index].write(new Uint32Array([1]));
      await runtime.readSummary();
      expect(runtime.summary).toBeNull();
      expect(runtime.error).toMatch(message);
      expect(runtime.getTableColumns()).toBeUndefined();
      diagnostics[index].write(new Uint32Array([0]));
    }
  } finally {
    outputs.destroy();
    await session.destroy(Promise.resolve());
    device.destroy();
  }
});

test('Local Moran reports both causes represented by its combined inference flag', async () => {
  const runtime = makeRuntime('local-moran-points');
  Object.assign(runtime, {
    localMoranOutputs: {
      invalidCount: readWords(new Uint32Array([0])),
      inferenceOverflow: readWords(new Uint32Array([1]))
    }
  });
  await runtime.readSummary();
  expect(runtime.summary).toBeNull();
  expect(runtime.error).toBe(
    'Local Moran permutation inference is unavailable because weights are incomplete or the neighbor limit was exceeded'
  );
});
