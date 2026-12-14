// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import {expect, test, vi} from 'vitest';
import {selectionParameterKey} from '../src/dataframe/selection';
import {executeTool} from '../src/workspace/processing/execution';
import {provideSharedDevice} from '../src/workspace/processing/gpu/device';
import type {ProcessingTool, ToolRun} from '../src/workspace/processing/types';
import {createLayer, type MapDataset} from '../src/workspace/session';

const dataset: MapDataset = {
  name: 'Sites',
  features: [
    {
      type: 'Feature',
      geometry: {type: 'Point', coordinates: [1, 2]},
      properties: {}
    }
  ]
};
const layer = createLayer(dataset, 'sites');

test.each([
  'caller',
  'device'
] as const)('cancels a pending tool through the %s signal', async origin => {
  const device = {type: 'webgpu', isLost: false, destroy: vi.fn()} as unknown as Device;
  const withdraw = provideSharedDevice(device);
  const controller = new AbortController();
  let complete!: (dataset: MapDataset) => void;
  const pending = new Promise<MapDataset>(resolve => {
    complete = resolve;
  });
  const run = vi.fn((_input: ToolRun) => pending);
  const tool: ProcessingTool = {
    id: 'sites',
    name: 'Sites',
    engine: 'WebGPU',
    group: '',
    question: '',
    description: '',
    output: '',
    fields: [],
    run
  };
  try {
    const result = executeTool(tool, {
      layer,
      kind: layer.kind,
      layers: [layer],
      rows: [0],
      values: {},
      signal: controller.signal
    });
    await vi.waitFor(() => expect(run).toHaveBeenCalledOnce());
    const executionSignal = run.mock.calls[0][0].signal;
    expect(executionSignal.aborted).toBe(false);
    if (origin === 'device') withdraw();
    else controller.abort();
    expect(executionSignal.aborted).toBe(true);
    await expect(result).rejects.toBe(executionSignal.reason);
    complete(dataset);
    expect(device.isLost).toBe(false);
    expect(device.destroy).not.toHaveBeenCalled();
  } finally {
    complete(dataset);
    withdraw();
  }
});

test('equivalent SQL controls have the same selection key in any property order', () => {
  expect(selectionParameterKey({maximum: 2, minimum: 1})).toEqual(
    selectionParameterKey({minimum: 1, maximum: 2})
  );
  expect(selectionParameterKey({minimum: 2})).not.toEqual(selectionParameterKey({minimum: 1}));
});
