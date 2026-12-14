// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, test, vi} from 'vitest';
import type {MapFeature} from '../src/map/features';
import networkJunctions from '../src/workspace/processing/gpu/network-junctions';
import networkNearest from '../src/workspace/processing/gpu/network-nearest';
import networkRoute from '../src/workspace/processing/gpu/network-route';
import {runNetwork} from '../src/workspace/processing/network-analysis';
import type {ToolRun} from '../src/workspace/processing/types';
import {createLayer, type MapDataset} from '../src/workspace/session';

const engines = {route: networkRoute, nearest: networkNearest, junctions: networkJunctions};

function street(
  start: number[],
  end: number[],
  minutes: number,
  oneWay = 1,
  reverse = minutes
): MapFeature {
  return {
    type: 'Feature',
    geometry: {type: 'LineString', coordinates: [start, end]},
    properties: {minutes, oneWay, reverse}
  };
}

async function fixture(
  streets: MapFeature[],
  facilityCoordinates = [[0, 0]],
  demandCoordinates = [[0.25, 0]]
): Promise<ToolRun> {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Street engine parity requires WebGPU.');
  const layer = createLayer({name: 'Streets', features: streets}, 'streets');
  function points(name: string, positions: number[][]) {
    return createLayer(
      {
        name,
        features: positions.map((coordinates, index) => ({
          type: 'Feature',
          geometry: {type: 'Point', coordinates},
          properties: {name: name + ' ' + (index + 1)}
        }))
      },
      name
    );
  }
  const facilities = points('Facility', facilityCoordinates);
  const demand = points('Demand', demandCoordinates);
  return {
    layer,
    layers: [layer, facilities, demand],
    rows: streets.map((_, index) => index),
    kind: 'line',
    values: {
      facilities: facilities.id,
      demand: demand.id,
      cost: 'field',
      minutes: 'minutes',
      reverse: 'reverse',
      oneWay: 'oneWay',
      snap: 0
    },
    signal: new AbortController().signal,
    device
  };
}

function expectExactResult(accelerator: keyof typeof engines, gpu: MapDataset, cpu: MapDataset) {
  expect({...gpu, source: cpu.source}).toEqual(cpu);
  expect(gpu.source).toContain('WebGPU');
  for (const contributor of engines[accelerator].contributors ?? [])
    expect(gpu.source).toContain(contributor);
}

test('GPU route preserves the directed path, snapped endpoints and CPU summary', async () => {
  const input = await fixture(
    [street([0, 0], [0.125, 0], 2), street([0.125, 0], [0.25, 0], 3, 0, 7)],
    [
      [0.0625, 0],
      [0.25, 0]
    ],
    [
      [0.25, 0],
      [0.0625, 0]
    ]
  );
  if (!input.device) throw new Error('Missing test device.');
  const submit = vi.spyOn(input.device, 'submit');
  const destroy = vi.spyOn(input.device, 'destroy');
  const progress = vi.fn();
  try {
    const cpu = await runNetwork('route', input);
    const gpu = await networkRoute.run({...input, progress});
    expectExactResult('route', gpu, cpu);
    expect(gpu.features).toEqual([
      {
        type: 'Feature',
        geometry: {
          type: 'LineString',
          coordinates: [
            [0.0625, 0],
            [0.125, 0],
            [0.25, 0]
          ]
        },
        properties: {
          from: 'Facility 1',
          to: 'Demand 1',
          travelMinutes: 4,
          startSnapMeters: 0,
          endSnapMeters: 0
        }
      }
    ]);
    expect(gpu.summary?.[0]).toEqual({label: 'Travel time (min)', value: 4});
    expect(submit).toHaveBeenCalled();
    expect(destroy).not.toHaveBeenCalled();
    expect(progress).toHaveBeenCalledWith(0.6, expect.stringContaining('directed route'));
    const backwards = {...input, values: {...input.values, origin: 2, destination: 2}};
    await expect(runNetwork('route', backwards)).rejects.toThrow('No directed route');
    await expect(networkRoute.run(backwards)).rejects.toThrow('No directed route');
    const coincident = {...input, values: {...input.values, destination: 2}};
    await expect(networkRoute.run(coincident)).rejects.toThrow(
      'Both points snap to the same location'
    );
  } finally {
    submit.mockRestore();
    destroy.mockRestore();
  }
}, 60000);

test('GPU nearest follows demand-to-facility direction, breaks exact ties by row and preserves nulls', async () => {
  const input = await fixture(
    [street([0, 0], [0.25, 0], 3), street([0, 0], [0, 0.25], 3), street([0.25, 0], [0.5, 0], 2)],
    [
      [0.25, 0],
      [0, 0.25]
    ],
    [
      [0, 0],
      [0.125, 0],
      [0.5, 0]
    ]
  );
  const gpu = await networkNearest.run(input);
  expectExactResult('nearest', gpu, await runNetwork('nearest', input));
  expect(gpu.features.map(feature => feature.properties)).toEqual([
    {name: 'Demand 1', facility: 'Facility 1', facilityRow: 1, travelMinutes: 3, snapMeters: 0},
    {name: 'Demand 2', facility: 'Facility 1', facilityRow: 1, travelMinutes: 1.5, snapMeters: 0},
    {name: 'Demand 3', facility: null, facilityRow: null, travelMinutes: null, snapMeters: 0}
  ]);
}, 60000);

test('GPU junction counts retain parallel directed links and distinct neighbors', async () => {
  const input = await fixture([
    street([0, 0], [0.125, 0], 0),
    street([0, 0], [0.125, 0], 2),
    street([0.125, 0], [0.25, 0], 2, -1),
    {
      type: 'Feature',
      geometry: {
        type: 'MultiLineString',
        coordinates: [
          [
            [0.25, 0],
            [0.375, 0]
          ],
          [
            [0.375 + 1e-10, 0],
            [0.375 + 1e-10, 0]
          ]
        ]
      },
      properties: {minutes: 2, reverse: 2, oneWay: 0}
    }
  ]);
  const gpu = await networkJunctions.run(input);
  expectExactResult('junctions', gpu, await runNetwork('junctions', input));
  expect(gpu.features.map(feature => feature.properties)).toEqual([
    {node: 0, degree: 1, incoming: 0, outgoing: 2, deadEnd: true},
    {node: 1, degree: 2, incoming: 3, outgoing: 0, deadEnd: false},
    {node: 2, degree: 2, incoming: 1, outgoing: 2, deadEnd: false},
    {node: 3, degree: 1, incoming: 1, outgoing: 1, deadEnd: true},
    {node: 4, degree: 0, incoming: 0, outgoing: 0, deadEnd: false}
  ]);
}, 60000);

test('GPU per-segment float32 accumulation can change the selected route', async () => {
  const origin = [0, 0];
  const destination = [7 / 32, 0];
  const chain = Array.from({length: 7}, (_, index) =>
    street([index / 32, 0], [(index + 1) / 32, 0], 0.1)
  );
  const input = await fixture(
    [...chain, street(origin, destination, 0.70000002)],
    [origin],
    [destination]
  );
  const [cpu, gpu] = [await runNetwork('route', input), await networkRoute.run(input)];
  const cpuMinutes = Number(cpu.features[0].properties['travelMinutes']);
  const gpuMinutes = Number(gpu.features[0].properties['travelMinutes']);
  // The CPU rounds the final sum once. The GPU chain ties the direct segment after seven adds.
  expect(cpuMinutes).toBe(Math.fround(0.7));
  expect(gpuMinutes).toBe(Math.fround(0.70000002));
  expect(Math.abs(cpuMinutes - gpuMinutes)).toBeLessThan(1e-7);
  expect(cpu.features[0].geometry).toMatchObject({
    coordinates: Array.from({length: 8}, (_, index) => [index / 32, 0])
  });
  expect(gpu.features[0].geometry).toEqual({
    type: 'LineString',
    coordinates: [origin, destination]
  });
}, 60000);

test('GPU per-segment rounding can tie a facility pair that CPU distinguishes', async () => {
  const origin = [0, 0];
  const chain = Array.from({length: 5}, (_, index) =>
    street([index / 32, 0], [(index + 1) / 32, 0], 0.1)
  );
  const input = await fixture(
    [...chain, street(origin, [0, 0.25], 0.5)],
    [
      [5 / 32, 0],
      [0, 0.25]
    ],
    [origin]
  );
  const cpu = await runNetwork('nearest', input);
  const gpu = await networkNearest.run(input);
  expect(cpu.features[0].properties).toMatchObject({facilityRow: 2, travelMinutes: 0.5});
  expect(gpu.features[0].properties).toMatchObject({facilityRow: 1, travelMinutes: 0.5});
}, 60000);

test('GPU nearest completes zero-cost label propagation along a long directed chain', async () => {
  const chain = Array.from({length: 192}, (_, index) =>
    street([(index + 1) / 1024, 0], [index / 1024, 0], 0)
  );
  const destination = [192 / 1024, 0];
  const input = await fixture(chain, [[0, 0], destination], [destination]);
  const gpu = await networkNearest.run(input);
  expectExactResult('nearest', gpu, await runNetwork('nearest', input));
  expect(gpu.features[0].properties).toMatchObject({facilityRow: 1, travelMinutes: 0});
}, 60000);

test('cancelling a route before submission destroys its uploaded buffers', async () => {
  const input = await fixture([street([0, 0], [0.25, 0], 2)]);
  if (!input.device) throw new Error('Missing test device.');
  const createBuffer = vi.spyOn(input.device, 'createBuffer');
  const submit = vi.spyOn(input.device, 'submit');
  const controller = new AbortController();
  const reason = new Error('Cancelled before submission');
  const destroySpies: ReturnType<typeof vi.spyOn>[] = [];
  try {
    await expect(
      networkRoute.run({
        ...input,
        signal: controller.signal,
        progress(fraction) {
          if (fraction !== 0.6) return;
          for (const result of createBuffer.mock.results) {
            if (result.type === 'return') destroySpies.push(vi.spyOn(result.value, 'destroy'));
          }
          controller.abort(reason);
        }
      })
    ).rejects.toBe(reason);
    expect(destroySpies.length).toBeGreaterThan(0);
    for (const destroy of destroySpies) expect(destroy).toHaveBeenCalledOnce();
    expect(submit).not.toHaveBeenCalled();
  } finally {
    for (const destroy of destroySpies) destroy.mockRestore();
    createBuffer.mockRestore();
    submit.mockRestore();
  }
}, 60000);

test('shared network searches report catchment work and allow cancellation before closure replay', async () => {
  const road = street([0, 0], [0.25, 0], 0.1, 0);
  road.properties['closed'] = 1;
  const input = await fixture([road]);
  if (!input.device) throw new Error('Missing test device.');
  const progress = vi.fn();
  const values = {...input.values, budget: 0.1, closure: 'closed'};
  const catchment = await runNetwork('catchment', {...input, values, engine: 'WebGPU', progress});
  expect(catchment.features[0].properties).toMatchObject({pointsReached: 1, reachableDemand: 1});
  expect(progress).toHaveBeenCalledWith(0.6, expect.stringContaining('reachable demand'));

  const submit = vi.spyOn(input.device, 'submit');
  const controller = new AbortController();
  const reason = new Error('Cancelled between closure passes');
  let baselineSubmissions = 0;
  try {
    await expect(
      runNetwork('disruption', {
        ...input,
        values,
        engine: 'WebGPU',
        signal: controller.signal,
        progress(fraction) {
          if (fraction !== 0.8) return;
          baselineSubmissions = submit.mock.calls.length;
          controller.abort(reason);
        }
      })
    ).rejects.toBe(reason);
    expect(baselineSubmissions).toBeGreaterThan(0);
    expect(submit).toHaveBeenCalledTimes(baselineSubmissions);
  } finally {
    submit.mockRestore();
  }
}, 60000);

test('both engines reject empty selections and missing street attributes', async () => {
  const input = await fixture([street([0, 0], [0.25, 0], 2)]);
  for (const task of ['route', 'nearest', 'junctions'] as const) {
    const empty = {...input, rows: []};
    await expect(runNetwork(task, empty)).rejects.toThrow('Include at least one street');
    await expect(engines[task].run(empty)).rejects.toThrow('Include at least one street');
    const missing = {
      ...input,
      values: {
        ...input.values,
        ...(task === 'junctions' ? {oneWay: 'absent'} : {minutes: 'absent'})
      }
    };
    const message = task === 'junctions' ? 'Set one-way' : 'Invalid travel time';
    await expect(runNetwork(task, missing)).rejects.toThrow(message);
    await expect(engines[task].run(missing)).rejects.toThrow(message);
  }
}, 60000);
