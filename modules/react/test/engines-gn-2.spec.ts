// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it, vi} from 'vitest';
import networkBands from '../src/workspace/processing/gpu/network-bands';
import networkCatchment from '../src/workspace/processing/gpu/network-catchment';
import networkDisruption from '../src/workspace/processing/gpu/network-disruption';
import {networkTools} from '../src/workspace/processing/network';
import {getReportSummary} from '../src/workspace/processing/result-data';
import type {ToolRun} from '../src/workspace/processing/types';
import {createLayer, type MapDataset} from '../src/workspace/session';

const implementations = [
  ['bands', networkBands],
  ['catchment', networkCatchment],
  ['disruption', networkDisruption]
] as const;
type Task = (typeof implementations)[number][0];
const precisionFields = {
  bands: {CPU: ['travelMinutes'], WebGPU: ['travelMinutes', 'bandDemand']},
  catchment: {CPU: [], WebGPU: ['reachableDemand']},
  disruption: {
    CPU: ['travelMinutes', 'afterMinutes'],
    WebGPU: ['travelMinutes', 'afterMinutes', 'beforeAccess', 'afterAccess']
  }
};

function street(start: number, end: number, minutes: number | null, closed = 0, oneWay = 0) {
  return {
    type: 'Feature',
    geometry: {
      type: 'LineString',
      coordinates: [
        [start, 0],
        [end, 0]
      ]
    },
    properties: {minutes, closed, oneWay}
  } satisfies MapDataset['features'][number];
}

function points(id: string, coordinates: number[], weights: number[]) {
  return createLayer(
    {
      name: id,
      features: coordinates.map((longitude, row) => ({
        type: 'Feature',
        geometry: {type: 'Point', coordinates: [longitude, 0]},
        properties: {name: id + ' ' + (row + 1), weight: weights[row]}
      }))
    },
    id
  );
}

function fixture(
  streets = [street(0, 0.01, 0.1, 1), street(0.01, 0.02, 0.2, 0, 1), street(0.03, 0.04, 0.1)],
  facilities = points('Facilities', [0, 0.02], [32, 64]),
  demand = points('Demand', [0.005, 0.01, 0.015, 0.02, 0.03], [8, 12, 16, 20, 24])
): ToolRun {
  const layer = createLayer({name: 'Roads', features: streets}, 'roads');
  return {
    layer,
    layers: [layer, facilities, demand],
    rows: streets.map((_, row) => row),
    kind: layer.kind,
    values: {
      facilities: facilities.id,
      demand: demand.id,
      cost: 'field',
      minutes: 'minutes',
      oneWay: 'oneWay',
      closure: 'closed',
      weight: 'weight',
      opportunities: 'weight',
      bands: '0.09, 0.1',
      budget: 0.1,
      snap: 0
    },
    signal: new AbortController().signal
  };
}

function runCPU(task: Task, input: ToolRun) {
  const tool = networkTools.find(candidate => candidate.id === 'network-' + task)!;
  return tool.run({...input, engine: 'CPU', device: undefined});
}

function analyticalResult(dataset: MapDataset) {
  const {source: _source, summary: _summary, ...result} = dataset;
  return {...result, summary: getReportSummary(dataset) ?? []};
}

function expectPrecision(dataset: MapDataset, fields: readonly string[]) {
  const precision = dataset.summary?.filter(entry => entry.label === 'float32Fields') ?? [];
  expect(precision).toEqual(
    fields.length ? [{label: 'float32Fields', value: JSON.stringify(fields)}] : []
  );
}

async function createInput(input: ToolRun) {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('GN-2 network engine specs require WebGPU.');
  return {...input, device};
}

it('matches weighted directed network outputs at inclusive decimal boundaries', async () => {
  const input = await createInput(fixture());
  const submit = vi.spyOn(input.device, 'submit');
  const destroy = vi.spyOn(input.device, 'destroy');
  const progress = vi.fn();
  try {
    for (const [task, implementation] of implementations) {
      submit.mockClear();
      progress.mockClear();
      const cpu = await runCPU(task, input);
      const gpu = await implementation.run({...input, progress});
      expect(analyticalResult(gpu)).toEqual(analyticalResult(cpu));
      expectPrecision(cpu, precisionFields[task].CPU);
      expectPrecision(gpu, precisionFields[task].WebGPU);
      expect(gpu.source).toContain('WebGPU');
      for (const contributor of implementation.contributors ?? [])
        expect(gpu.source).toContain(contributor);
      expect(submit).toHaveBeenCalled();
      expect(progress.mock.lastCall?.[0]).toBe(1);
      if (task === 'bands') {
        expect(implementation.contributors).toEqual([
          'GPUNetworkServiceAreas',
          'GPUClassAssignment',
          'GPUGroupStatistics'
        ]);
        expect(gpu.table).toEqual([
          {throughMinutes: 0.09, points: 2, demand: 28},
          {throughMinutes: 0.1, points: 1, demand: 12}
        ]);
        expect(gpu.features.map(feature => feature.properties['band'])).toEqual([
          '0–0.09',
          '0.09–0.1',
          'Over 0.1',
          '0–0.09',
          'Unreachable'
        ]);
        expect(getReportSummary(gpu)).toEqual([
          {label: 'Outside bands', value: 1},
          {label: 'Disconnected', value: 1}
        ]);
      } else if (task === 'catchment') {
        expect(gpu.features.map(feature => feature.properties['pointsReached'])).toEqual([2, 1]);
        expect(gpu.features.map(feature => feature.properties['reachableDemand'])).toEqual([
          20, 20
        ]);
      } else {
        expect(gpu.features[0].properties).toMatchObject({cutOff: true, accessLost: 32});
        expect(gpu.features[1].properties).toMatchObject({
          travelMinutes: Math.fround(0.1),
          afterMinutes: Math.fround(0.2),
          cutOff: false,
          beforeAccess: 32,
          afterAccess: 0,
          accessLost: 32
        });
      }
    }
    expect(destroy).not.toHaveBeenCalled();
  } finally {
    submit.mockRestore();
    destroy.mockRestore();
  }
}, 60_000);

it('rejects empty street selections and missing travel times before any submission', async () => {
  const input = await createInput(fixture([street(0, 0.01, null), street(0.01, 0.02, 0.2)]));
  const submit = vi.spyOn(input.device, 'submit');
  try {
    for (const [task, implementation] of implementations) {
      await expect(runCPU(task, {...input, rows: []})).rejects.toThrow(
        'Include at least one street'
      );
      await expect(implementation.run({...input, rows: []})).rejects.toThrow(
        'Include at least one street'
      );
      await expect(runCPU(task, input)).rejects.toThrow('Invalid travel time at street row 1');
      await expect(implementation.run(input)).rejects.toThrow(
        'Invalid travel time at street row 1'
      );
    }
    expect(submit).not.toHaveBeenCalled();
  } finally {
    submit.mockRestore();
  }
}, 60_000);

it('allows overlapping catchments and keeps fractional demand totals within 1e-7', async () => {
  const input = await createInput(
    fixture(
      [street(0, 0.01, 0.1)],
      points('Facilities', [0, 0], [1, 1]),
      points('Demand', [0, 0.01], [0.1, 0.2])
    )
  );
  const cpuBands = await runCPU('bands', {...input, values: {...input.values, bands: '0.1'}});
  const gpuBands = await networkBands.run({...input, values: {...input.values, bands: '0.1'}});
  const bandDemand = Number(gpuBands.table?.[0].demand);
  expect(gpuBands.table?.[0].points).toBe(2);
  expect(Math.abs(bandDemand - Number(cpuBands.table?.[0].demand))).toBeLessThan(1e-7);
  expect(bandDemand).not.toBe(cpuBands.table?.[0].demand);
  expect(gpuBands.features[1].properties['facilityRow']).toBe(1);
  const cpuCatchment = await runCPU('catchment', input);
  const gpuCatchment = await networkCatchment.run(input);
  for (const [row, feature] of gpuCatchment.features.entries()) {
    expect(feature.properties['pointsReached']).toBe(2);
    const cpuDemand = cpuCatchment.features[row].properties['reachableDemand'];
    expect(
      Math.abs(Number(feature.properties['reachableDemand']) - Number(cpuDemand))
    ).toBeLessThan(1e-7);
    expect(feature.properties['reachableDemand']).not.toBe(cpuDemand);
  }
}, 60_000);

it('exposes float32 path accumulation at a budget boundary in all three engines', async () => {
  const budget = 2 ** 24;
  const input = await createInput(
    fixture(
      [street(0, 0.01, budget), street(0.01, 0.02, 1), street(0.02, 0.03, 1, 1)],
      points('Facilities', [0], [8]),
      points('Demand', [0.03], [4])
    )
  );
  input.values = {...input.values, bands: String(budget), budget};
  for (const [task, implementation] of implementations) {
    const cpu = (await runCPU(task, input)).features[0].properties;
    const gpu = (await implementation.run(input)).features[0].properties;
    if (task === 'catchment') {
      expect(cpu).toMatchObject({pointsReached: 0, reachableDemand: 0});
      expect(gpu).toMatchObject({pointsReached: 1, reachableDemand: 4});
    } else {
      expect(cpu['travelMinutes']).toBe(budget + 2);
      expect(gpu['travelMinutes']).toBe(budget);
      if (task === 'bands') {
        expect(cpu['bandMinutes']).toBeNull();
        expect(gpu['bandMinutes']).toBe(budget);
      } else {
        expect(cpu).toMatchObject({cutOff: true, accessLost: 0});
        expect(gpu).toMatchObject({cutOff: true, accessLost: 8});
      }
    }
  }
}, 60_000);

it('can turn a near tie into a facility-row tie and round away a small closure loss', async () => {
  const cost = 2 ** 24;
  const input = await createInput(
    fixture(
      [
        street(0, 0.01, cost),
        street(0.01, 0.02, 1),
        street(0.02, 0.03, 1, 1),
        street(0.04, 0.03, cost)
      ],
      points('Facilities', [0, 0.04], [1, cost]),
      points('Demand', [0.03], [1])
    )
  );
  input.values = {...input.values, bands: String(cost), budget: cost + 2};
  const cpuBands = await runCPU('bands', input);
  const gpuBands = await networkBands.run(input);
  expect(cpuBands.features[0].properties['facilityRow']).toBe(2);
  expect(gpuBands.features[0].properties['facilityRow']).toBe(1);
  const cpu = await runCPU('disruption', input);
  const gpu = await networkDisruption.run(input);
  expect(cpu.features[0].properties).toMatchObject({
    facilityRow: 2,
    afterFacility: 'Facilities 2',
    cutOff: false,
    accessLost: 1
  });
  expect(gpu.features[0].properties).toMatchObject({
    facilityRow: 1,
    afterFacility: 'Facilities 2',
    cutOff: false,
    accessLost: 0
  });
  expect(cpu.summary).toContainEqual({label: 'Points losing access', value: 1});
  expect(gpu.summary).toContainEqual({label: 'Points losing access', value: 0});
}, 60_000);
