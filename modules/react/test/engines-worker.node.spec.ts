// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, onTestFinished, test, vi} from 'vitest';
import {createLayer} from '../src/workspace/session';
import {projectWorkerInput, type WorkerInput} from '../src/workspace/processing/cpu/worker-input';
import type {ProcessingTool} from '../src/workspace/processing/types';

vi.mock('../src/workspace/processing/tools', () => {
  throw new Error('The processing worker must dispatch through the CPU catalog.');
});

vi.mock('@luma.gl/graph/api', () => {
  throw new Error('Engine catalog loading must defer GPU graph code.');
});

test('CPU worker startup and selected-vector dispatch do not load the WebGPU catalog', async () => {
  const postMessage = vi.fn();
  const worker: {
    postMessage: typeof postMessage;
    onmessage?: (message: {data: {id: string; input: WorkerInput}}) => Promise<void>;
  } = {postMessage};
  vi.stubGlobal('self', worker);
  onTestFinished(() => {
    vi.unstubAllGlobals();
  });
  await import('../src/workspace/processing/runner.worker');
  const layer = createLayer(
    {
      name: 'Sites',
      features: [0, 1, 2].map(value => ({
        type: 'Feature',
        geometry: {type: 'Point', coordinates: [value, 0]},
        properties: {value}
      }))
    },
    'sites'
  );
  const definition: Pick<ProcessingTool, 'id' | 'fields'> = {id: 'extract', fields: []};
  const input = projectWorkerInput(definition, {
    layer,
    layers: [layer],
    kind: layer.kind,
    rows: [2, 0],
    values: {},
    signal: new AbortController().signal
  });
  await worker.onmessage!({data: {id: definition.id, input: structuredClone(input)}});
  expect(postMessage).toHaveBeenCalledWith(
    {
      type: 'result',
      dataset: expect.objectContaining({features: [layer.features[2], layer.features[0]]})
    },
    {transfer: []}
  );
});

test('loading alternate indexes leaves graph code deferred', async () => {
  const {gpuEngines} = await import('../src/workspace/processing/gpu');
  const {cpuEngines} = await import('../src/workspace/processing/cpu');
  expect(gpuEngines['catchment']?.run).toBeTypeOf('function');
  expect(gpuEngines['catchment']?.contributors).toContain('GPUNeighborSearch');
  expect(cpuEngines['kriging-with-diagnostics']?.run).toBeTypeOf('function');
});
