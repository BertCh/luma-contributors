// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import {expect, test, vi} from 'vitest';
import networkJunctions from '../src/workspace/processing/gpu/network-junctions';
import networkNearest from '../src/workspace/processing/gpu/network-nearest';
import networkRoute from '../src/workspace/processing/gpu/network-route';
import {
  countLinks,
  findRoute,
  findServices,
  packJunctionIncidences
} from '../src/workspace/processing/gpu/network-search';
import {getToolDefaults} from '../src/workspace/processing/parameters';
import {processingTools} from '../src/workspace/processing/tools';
import type {ToolRun} from '../src/workspace/processing/types';
import {createLayer} from '../src/workspace/session';

vi.mock(import('../src/workspace/processing/gpu/network-search'), {spy: true});

function fixture(maxStorageBufferBindingSize = 128 * 1024 ** 2) {
  const layer = createLayer(
    {
      name: 'Roads',
      features: [
        {
          type: 'Feature',
          geometry: {
            type: 'LineString',
            coordinates: [
              [0, 0],
              [0.25, 0]
            ]
          },
          properties: {minutes: 0.1, oneWay: 1}
        }
      ]
    },
    'roads'
  );
  function point(id: string, longitude: number) {
    return createLayer(
      {
        name: id,
        features: [
          {
            type: 'Feature',
            geometry: {type: 'Point', coordinates: [longitude, 0]},
            properties: {name: id}
          }
        ]
      },
      id
    );
  }
  const facilities = point('start', 0);
  const demand = point('end', 0.25);
  const createBuffer = vi.fn();
  const input: ToolRun = {
    layer,
    layers: [layer, facilities, demand],
    rows: [0],
    kind: 'line',
    values: {
      facilities: facilities.id,
      demand: demand.id,
      cost: 'field',
      minutes: 'minutes',
      oneWay: 'oneWay',
      snap: 0
    },
    device: {
      type: 'webgpu',
      isLost: false,
      limits: {maxBufferSize: 256 * 1024 ** 2, maxStorageBufferBindingSize},
      createBuffer
    } as unknown as Device,
    signal: new AbortController().signal
  };
  return {input, createBuffer};
}

test('packs both incidences and treats an allowed zero-cost direction as a link', () => {
  const result = packJunctionIncidences([
    {first: 0, last: 1, forward: 0, reverse: Infinity, closed: false, stops: new Map()},
    {first: 1, last: 0, forward: Infinity, reverse: 2, closed: false, stops: new Map()}
  ]);
  expect(result.nodes).toEqual(Uint32Array.of(0, 1, 1, 0));
  expect(result.neighbors).toEqual(Float32Array.of(1, 0, 0, 1));
  expect(result.outgoingSamples).toEqual(Float32Array.of(1, NaN, NaN, 1));
  expect(result.incomingSamples).toEqual(Float32Array.of(NaN, 1, 1, NaN));
});

test('route packs travel direction and assembles GPU path rows, float32 cost and summary', async () => {
  const {input} = fixture();
  const travelMinutes = Math.fround(0.1);
  vi.mocked(findRoute).mockResolvedValueOnce({path: Uint32Array.of(0, 1), travelMinutes});
  const dataset = await networkRoute.run(input);
  expect(findRoute).toHaveBeenCalledWith(
    expect.objectContaining({device: input.device, engine: 'WebGPU'}),
    {
      offsets: Uint32Array.of(0, 1, 1),
      neighbors: Uint32Array.of(1),
      weights: Float32Array.of(travelMinutes)
    },
    0,
    1
  );
  expect(dataset.features[0]).toEqual({
    type: 'Feature',
    geometry: {
      type: 'LineString',
      coordinates: [
        [0, 0],
        [0.25, 0]
      ]
    },
    properties: {from: 'start', to: 'end', travelMinutes, startSnapMeters: 0, endSnapMeters: 0}
  });
  expect(dataset.summary).toEqual([
    {label: 'Travel time (min)', value: travelMinutes},
    {label: 'Start snap (m)', value: 0},
    {label: 'End snap (m)', value: 0},
    {label: 'float32Fields', value: '["travelMinutes"]'}
  ]);
  expect(dataset.source).toContain('WebGPU · GPUNetworkReachability, GPUNetworkPathExtraction');
});

test('nearest packs transposed travel and assembles a GPU unreachable row', async () => {
  const {input} = fixture();
  vi.mocked(findServices).mockResolvedValueOnce({
    baseline: {
      assignments: Uint32Array.of(0xffffffff),
      costs: Float32Array.of(Infinity),
      opportunities: undefined
    }
  });
  const dataset = await networkNearest.run(input);
  expect(findServices).toHaveBeenCalledWith(
    expect.objectContaining({device: input.device, engine: 'WebGPU'}),
    {
      offsets: Uint32Array.of(0, 0, 1),
      neighbors: Uint32Array.of(0),
      weights: Float32Array.of(0.1)
    },
    {sources: [{node: 0, snapMeters: 0}], targets: [{node: 1, snapMeters: 0}]},
    undefined
  );
  expect(dataset.features[0].properties).toEqual({
    name: 'end',
    facility: null,
    facilityRow: null,
    travelMinutes: null,
    snapMeters: 0
  });
  expect(dataset.summary).toEqual([{label: 'float32Fields', value: '["travelMinutes"]'}]);
  expect(dataset.source).toContain('WebGPU · GPUNetworkServiceAreas');
});

test('junction result maps the three GPU counts onto original coordinates', async () => {
  const {input} = fixture();
  vi.mocked(countLinks).mockResolvedValueOnce({
    degree: Uint32Array.of(1, 1),
    incoming: Uint32Array.of(0, 1),
    outgoing: Uint32Array.of(1, 0)
  });
  const result = await networkJunctions.run(input);
  expect(result.features).toEqual([
    {
      type: 'Feature',
      geometry: {type: 'Point', coordinates: [0, 0]},
      properties: {node: 0, degree: 1, incoming: 0, outgoing: 1, deadEnd: true}
    },
    {
      type: 'Feature',
      geometry: {type: 'Point', coordinates: [0.25, 0]},
      properties: {node: 1, degree: 1, incoming: 1, outgoing: 0, deadEnd: true}
    }
  ]);
  expect(result.source).toContain('WebGPU · GPUGroupStatistics');
  expect(result.summary).toBeUndefined();
});

test('the registered route reports the engine selected automatically and on fallback', async () => {
  const {input} = fixture();
  const tool = processingTools.find(candidate => candidate.id === 'network-route');
  if (!tool) throw new Error('Missing registered route tool.');
  const values = getToolDefaults(tool, input, {...input.values, reverse: ''});
  const travelMinutes = Math.fround(0.1);
  vi.mocked(findRoute).mockResolvedValueOnce({path: Uint32Array.of(0, 1), travelMinutes});
  const gpu = await tool.run({...input, values});
  expect(gpu.source).toContain('WebGPU · GPUNetworkReachability, GPUNetworkPathExtraction');
  expect(gpu.summary?.[0]).toEqual({label: 'Engine', value: 'WebGPU'});

  const lostDevice = {type: 'webgpu', isLost: true} as Device;
  const cpu = await tool.run({...input, values, device: lostDevice});
  expect(cpu.features).toEqual(gpu.features);
  expect(cpu.summary?.slice(0, 2)).toEqual([
    {label: 'Engine', value: 'CPU'},
    {label: 'Engine selection', value: 'WebGPU unavailable. Ran on CPU.'}
  ]);
});

test('device and capacity failures occur before buffer allocation', async () => {
  const {input, createBuffer} = fixture(16);
  for (const engine of [networkRoute, networkNearest, networkJunctions]) {
    await expect(engine.run({...input, device: undefined})).rejects.toThrow(
      'live shared WebGPU device'
    );
    await expect(engine.run({...input, rows: new Array<number>(50001).fill(0)})).rejects.toThrow(
      'WebGPU street row limit is 50,000'
    );
  }
  await expect(networkRoute.run(input)).rejects.toThrow('16-byte binding limit');
  await expect(networkNearest.run(input)).rejects.toThrow('16-byte binding limit');
  await expect(networkJunctions.run(input)).rejects.toThrow('1 junction groups');
  expect(createBuffer).not.toHaveBeenCalled();
});

test('aborting a progress callback prevents the graph from submitting', async () => {
  const {input, createBuffer} = fixture();
  const controller = new AbortController();
  const reason = new Error('Stopped during preparation');
  await expect(
    networkJunctions.run({
      ...input,
      signal: controller.signal,
      progress: () => controller.abort(reason)
    })
  ).rejects.toBe(reason);
  expect(createBuffer).not.toHaveBeenCalled();
});
