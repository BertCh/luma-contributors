// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import {beforeEach, expect, it, vi} from 'vitest';
import {executeTool} from '../src/workspace/processing/execution';
import networkBands from '../src/workspace/processing/gpu/network-bands';
import networkCatchment from '../src/workspace/processing/gpu/network-catchment';
import networkDisruption from '../src/workspace/processing/gpu/network-disruption';
import {findCatchments, findServices} from '../src/workspace/processing/gpu/network-search';
import {getToolDefaults, withEngineSupportMessage} from '../src/workspace/processing/parameters';
import {networkTools} from '../src/workspace/processing/network';
import {getReportSummary} from '../src/workspace/processing/result-data';
import type {ProcessingTool, ToolRun} from '../src/workspace/processing/types';
import {createLayer} from '../src/workspace/session';

vi.mock(import('../src/workspace/processing/gpu/network-search'), () => ({
  findCatchments: vi.fn(),
  findServices: vi.fn()
}));

const device = {
  type: 'webgpu',
  isLost: false,
  limits: {maxBufferSize: 256 * 1024 ** 2, maxStorageBufferBindingSize: 128 * 1024 ** 2}
} as Device;
const constrainedDevice = {
  ...device,
  limits: {...device.limits, maxStorageBufferBindingSize: 16}
} as Device;

function fixture(): ToolRun {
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
              [0.01, 0]
            ]
          },
          properties: {minutes: 0.2, reverse: 4, oneWay: 1, closed: 1}
        },
        {
          type: 'Feature',
          geometry: {
            type: 'LineString',
            coordinates: [
              [0.01, 0],
              [0.02, 0]
            ]
          },
          properties: {minutes: 0.4, reverse: 0.6, oneWay: 0, closed: 0}
        }
      ]
    },
    'roads'
  );
  const facilities = createLayer(
    {
      name: 'Facilities',
      features: [
        {
          type: 'Feature',
          geometry: {type: 'Point', coordinates: [0.005, 0]},
          properties: {name: 'Park', capacity: 8}
        }
      ]
    },
    'facilities'
  );
  const demand = createLayer(
    {
      name: 'Demand',
      features: [
        {
          type: 'Feature',
          geometry: {type: 'Point', coordinates: [0.01, 0]},
          properties: {residents: 12}
        },
        {
          type: 'Feature',
          geometry: {type: 'Point', coordinates: [0.02, 0]},
          properties: {residents: 20}
        }
      ]
    },
    'demand'
  );
  return {
    layer,
    layers: [layer, facilities, demand],
    rows: [0, 1],
    kind: layer.kind,
    values: {
      facilities: facilities.id,
      demand: demand.id,
      cost: 'field',
      minutes: 'minutes',
      reverse: 'reverse',
      oneWay: 'oneWay',
      closure: 'closed',
      weight: 'residents',
      opportunities: 'capacity',
      budget: 0.1,
      snap: 0
    },
    signal: new AbortController().signal,
    device
  };
}

beforeEach(() => vi.resetAllMocks());

it('packs outward catchment CSR, retains point weights and assembles the contributor rows', async () => {
  vi.mocked(findCatchments).mockResolvedValue({
    points: Float32Array.of(1),
    demand: Float32Array.of(12)
  });
  const input = fixture();
  const result = await networkCatchment.run(input);
  expect(findCatchments).toHaveBeenCalledWith(
    expect.objectContaining({device, engine: 'WebGPU'}),
    {
      offsets: Uint32Array.of(0, 1, 2, 3, 4),
      neighbors: Uint32Array.of(3, 2, 1, 1),
      weights: Float32Array.of(0.1, 0.4, 0.6, 0.1)
    },
    {
      sources: [{node: 3, snapMeters: 0}],
      targets: [
        {node: 1, snapMeters: 0},
        {node: 2, snapMeters: 0}
      ]
    },
    Math.fround(0.1),
    [12, 20]
  );
  expect(result.features[0]).toEqual({
    type: 'Feature',
    geometry: {type: 'Point', coordinates: [0.005, 0]},
    properties: {name: 'Park', capacity: 8, pointsReached: 1, reachableDemand: 12, snapMeters: 0}
  });
  expect(result.source).toContain('WebGPU · GPUNetworkCostMatrix, GPUNetworkAccessibility');
});

it('packs transposed disruption CSR and closes matching slots while preserving masks in the result', async () => {
  const disconnected = 0xffffffff;
  vi.mocked(findServices).mockResolvedValue({
    baseline: {
      assignments: Uint32Array.of(0, disconnected),
      costs: Float32Array.of(0.1, Infinity),
      opportunities: Float32Array.of(8, 0)
    },
    scenario: {
      assignments: Uint32Array.of(disconnected, disconnected),
      costs: Float32Array.of(Infinity, Infinity),
      opportunities: Float32Array.of(0, 0)
    }
  });
  const input = fixture();
  const result = await networkDisruption.run(input);
  const offsets = Uint32Array.of(0, 0, 2, 3, 4);
  const neighbors = Uint32Array.of(3, 2, 1, 0);
  expect(findServices).toHaveBeenCalledWith(
    expect.objectContaining({device, engine: 'WebGPU'}),
    {offsets, neighbors, weights: Float32Array.of(0.1, 0.6, 0.4, 0.1)},
    {
      sources: [{node: 3, snapMeters: 0}],
      targets: [
        {node: 1, snapMeters: 0},
        {node: 2, snapMeters: 0}
      ]
    },
    {
      network: {offsets, neighbors, weights: Float32Array.of(-1, 0.6, 0.4, -1)},
      budget: Math.fround(0.1),
      weights: [8]
    }
  );
  expect(result.features.map(feature => feature.properties)).toEqual([
    {
      residents: 12,
      facility: 'Park',
      facilityRow: 1,
      travelMinutes: Math.fround(0.1),
      snapMeters: 0,
      afterMinutes: null,
      afterFacility: null,
      delayMinutes: null,
      cutOff: true,
      beforeAccess: 8,
      afterAccess: 0,
      accessLost: 8
    },
    {
      residents: 20,
      facility: null,
      facilityRow: null,
      travelMinutes: null,
      snapMeters: 0,
      afterMinutes: null,
      afterFacility: null,
      delayMinutes: null,
      cutOff: false,
      beforeAccess: 0,
      afterAccess: 0,
      accessLost: 0
    }
  ]);
  expect(getReportSummary(result)).toEqual([
    {label: 'Cut off', value: 1},
    {label: 'Points losing access', value: 1},
    {label: 'Delayed trips', value: 0}
  ]);
  expect(result.summary?.filter(entry => entry.label === 'float32Fields')).toEqual([
    {label: 'float32Fields', value: '["travelMinutes","afterMinutes","beforeAccess","afterAccess"]'}
  ]);
  expect(result.source).toContain(
    'WebGPU · GPUNetworkServiceAreas, GPUNetworkCostMatrix, GPUNetworkAccessibility'
  );
});

it('rejects missing devices, empty selections, cancellation and missing weights before a search', async () => {
  const input = fixture();
  const abort = new AbortController();
  abort.abort(new Error('Cancelled GN-2 test'));
  for (const engine of [networkBands, networkCatchment, networkDisruption]) {
    await expect(engine.run({...input, device: undefined})).rejects.toThrow(
      'live shared WebGPU device'
    );
    await expect(engine.run({...input, rows: []})).rejects.toThrow('Include at least one street');
    await expect(engine.run({...input, signal: abort.signal})).rejects.toThrow(
      'Cancelled GN-2 test'
    );
    const missing = {
      ...input,
      values: {...input.values, weight: 'missing', opportunities: 'missing'}
    };
    expect(engine.supports?.(missing)).toBe(false);
    await expect(engine.run(missing)).rejects.toThrow('Use finite, nonnegative weights');
  }
  expect(findCatchments).not.toHaveBeenCalled();
  expect(findServices).not.toHaveBeenCalled();
});

it('rejects row, vertex, matrix pair and GPU byte limits before any allocation', async () => {
  const input = fixture();
  const longRoad = {
    ...input.layer,
    features: [
      {
        ...input.layer.features[0],
        geometry: {
          type: 'LineString' as const,
          coordinates: Array<[number, number]>(150_000).fill([0, 0])
        }
      }
    ]
  };
  const [roads, facilities, demand] = input.layers;
  const manyVertices = {
    ...input.layer,
    features: [
      {
        ...input.layer.features[0],
        geometry: {
          type: 'LineString' as const,
          coordinates: Array<[number, number]>(130_000).fill([0, 0])
        }
      }
    ]
  };
  const cases = [
    [networkBands, {...input, rows: Array<number>(50_001).fill(0)}, 'street row limit'],
    [networkBands, {...input, layer: longRoad, rows: [0]}, 'input vertex limit'],
    [networkBands, {...input, device: constrainedDevice}, '16-byte binding limit'],
    [
      networkCatchment,
      {
        ...input,
        layers: [roads, {...facilities, count: 3000}, {...demand, count: 2000}]
      },
      'pair limit is 5 million'
    ],
    [
      networkDisruption,
      {
        ...input,
        layers: [roads, {...facilities, count: 2000}, {...demand, count: 2000}]
      },
      'pair limit is 5 million'
    ],
    [
      networkCatchment,
      {
        ...input,
        layer: manyVertices,
        rows: [0],
        layers: [manyVertices, {...facilities, count: 40}, demand]
      },
      '64 MiB allocation budget'
    ]
  ] as const;
  for (const [engine, run, message] of cases) {
    expect(engine.supports?.(run)).toBe(false);
    await expect(engine.run(run)).rejects.toThrow(message);
  }
  expect(findCatchments).not.toHaveBeenCalled();
  expect(findServices).not.toHaveBeenCalled();
});

it('accepts a directed grid whose cost matrix fits in batches', async () => {
  const input = fixture();
  const width = 32;
  const height = 30;
  const coordinates: [number, number][] = Array.from({length: width * height}, (_, vertex) => [
    (vertex % width) / 1000,
    Math.floor(vertex / width) / 1000
  ]);
  const streets = coordinates.flatMap((position, vertex) => {
    const neighbors = [];
    if (vertex % width < width - 1) neighbors.push(coordinates[vertex + 1]);
    if (vertex < width * (height - 1)) neighbors.push(coordinates[vertex + width]);
    return neighbors.map(coordinate => ({
      type: 'Feature' as const,
      geometry: {type: 'LineString' as const, coordinates: [position, coordinate]},
      properties: {minutes: 1, reverse: 1, oneWay: 1, closed: 0}
    }));
  });
  const layer = createLayer({name: 'Grid streets', features: streets}, 'roads');
  const facilities = createLayer(
    {
      name: 'Facilities',
      features: coordinates.map(position => ({
        type: 'Feature',
        geometry: {type: 'Point', coordinates: position},
        properties: {}
      }))
    },
    'facilities'
  );
  const demand = createLayer(
    {
      name: 'Demand',
      features: coordinates.slice(0, 800).map(position => ({
        type: 'Feature',
        geometry: {type: 'Point', coordinates: position},
        properties: {residents: 1}
      }))
    },
    'demand'
  );
  vi.mocked(findCatchments).mockResolvedValue({
    points: new Float32Array(facilities.count),
    demand: new Float32Array(facilities.count)
  });
  const run = {
    ...input,
    layer,
    layers: [layer, facilities, demand],
    rows: streets.map((_, row) => row)
  };
  expect(networkCatchment.supports?.(run)).toBe(true);
  const result = await networkCatchment.run(run);
  expect(result.features).toHaveLength(960);
  expect(findCatchments).toHaveBeenCalledTimes(1);
  const [, topology, stops] = vi.mocked(findCatchments).mock.calls[0];
  expect(topology.weights).toHaveLength(1858);
  expect(stops.targets).toHaveLength(800);
});

it('records the engine that ran and falls back for GPU weight and device limits', async () => {
  const input = fixture();
  const native = networkTools.find(tool => tool.id === 'network-catchment')!;
  const tool: ProcessingTool = {
    ...native,
    engine: 'WebGPU',
    engines: {CPU: {run: native.run}, WebGPU: networkCatchment}
  };
  const values = getToolDefaults(tool, input, input.values);
  vi.mocked(findCatchments).mockResolvedValue({
    points: Float32Array.of(1),
    demand: Float32Array.of(12)
  });
  const gpu = await executeTool(tool, {...input, values});
  expect(gpu.summary).toContainEqual({label: 'Engine', value: 'WebGPU'});
  expect(gpu.source).toContain('WebGPU · GPUNetworkCostMatrix, GPUNetworkAccessibility');

  const constrained = await executeTool(tool, {...input, values, device: constrainedDevice});
  expect(constrained.summary).toContainEqual({label: 'Engine', value: 'CPU'});
  expect(constrained.features[0].properties).toMatchObject({pointsReached: 1, reachableDemand: 12});

  const [streets, facilities, demand] = input.layers;
  const tinyDemand = createLayer(
    {
      name: demand.name,
      features: demand.features.map((feature, row) => ({
        ...feature,
        properties: {residents: row === 0 ? 1e-45 : 20}
      }))
    },
    demand.id
  );
  const automatic = {
    ...input,
    layers: [streets, facilities, tinyDemand],
    values,
    device: undefined
  };
  const cpu = await executeTool(tool, automatic);
  expect(cpu.summary).toContainEqual({label: 'Engine', value: 'CPU'});
  expect(cpu.summary).toContainEqual({
    label: 'Engine selection',
    value: 'WebGPU does not support these inputs. Ran on CPU.'
  });
  expect(cpu.features[0].properties).toMatchObject({pointsReached: 1, reachableDemand: 1e-45});
  await expect(
    executeTool(withEngineSupportMessage(tool, 'WebGPU'), {...automatic, engine: 'WebGPU'})
  ).rejects.toThrow('Choose the CPU engine.');
  expect(findCatchments).toHaveBeenCalledTimes(1);
});
