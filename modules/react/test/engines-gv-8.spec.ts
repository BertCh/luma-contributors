// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, test} from 'vitest';
import type {MapFeature} from '../src/map/features';
import changeOfSupport from '../src/workspace/processing/gpu/change-of-support';
import dasymetricRedistribution from '../src/workspace/processing/gpu/dasymetric-redistribution';
import distributionByZone from '../src/workspace/processing/gpu/distribution-by-zone';
import straightLineCatchments from '../src/workspace/processing/gpu/straight-line-catchments';
import {getPreservedFieldSummary} from '../src/workspace/processing/gpu/gv-7-precision';
import {getGrid} from '../src/workspace/processing/raster-grid';
import type {ToolImplementation, ToolRun, ToolValues} from '../src/workspace/processing/types';
import {getTarget} from '../src/workspace/processing/vector-common';
import {transferTools} from '../src/workspace/processing/vector-transfer';
import {zoneTools} from '../src/workspace/processing/vector-zones';
import {createLayer, type MapDataset, type MapLayer} from '../src/workspace/session';

function point(longitude: number, latitude: number, value: number | null): MapFeature {
  return {
    type: 'Feature',
    geometry: {type: 'Point', coordinates: [longitude, latitude]},
    properties: {value}
  };
}

function rectangle(
  west: number,
  south: number,
  east: number,
  north: number,
  value = 0
): MapFeature {
  return {
    type: 'Feature',
    geometry: {
      type: 'Polygon',
      coordinates: [
        [
          [west, south],
          [east, south],
          [east, north],
          [west, north],
          [west, south]
        ]
      ]
    },
    properties: {value}
  };
}

function layer(id: string, features: MapFeature[], summary?: MapDataset['summary']) {
  return createLayer({name: id, features, summary}, id);
}

async function getInput(
  primary: MapLayer,
  target: MapLayer,
  values: ToolValues,
  additional?: MapLayer
): Promise<ToolRun> {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('GV-8 parity tests require WebGPU.');
  return {
    layer: primary,
    rows: primary.features.map((_, index) => index),
    kind: primary.kind,
    layers: additional ? [primary, target, additional] : [primary, target],
    values: {target: target.id, field: 'value', ...values},
    signal: new AbortController().signal,
    device
  };
}

function compareNumber(actual: unknown, expected: number, tolerance: number) {
  expect(typeof actual).toBe('number');
  expect(Math.abs(Number(actual) - expected)).toBeLessThanOrEqual(tolerance);
}

function properties(output: MapDataset) {
  return output.features.map(feature => feature.properties);
}

const computedFields = {
  'distribution-by-zone': ['lowerQuantile', 'median', 'upperQuantile'],
  'straight-line-catchments': ['occupiedMean'],
  'change-of-support': ['transferred', 'coverage'],
  'dasymetric-redistribution': ['transferred', 'sourceShares']
} as const;

type ToolId = keyof typeof computedFields;

function checkPrecision(id: ToolId, input: ToolRun, cpu: MapDataset, gpu: MapDataset) {
  const serviceGrid = id === 'straight-line-catchments' && Boolean(input.values['surface']);
  const ordinarySummary = ({summary = []}: MapDataset) =>
    summary.filter(({label}) => label !== 'float32Fields' && !(serviceGrid && label === 'grid'));
  expect(ordinarySummary(gpu)).toEqual(ordinarySummary(cpu));

  if (serviceGrid) {
    const gridLayer = createLayer(gpu, 'service-grid');
    const layout = getGrid({
      layer: gridLayer,
      layers: [gridLayer],
      kind: gridLayer.kind,
      rows: gridLayer.features.map((_, row) => row)
    });
    expect(layout.float32Bands).toEqual(['cellMean']);
    return;
  }

  const isTransfer = id === 'change-of-support' || id === 'dasymetric-redistribution';
  const ledger =
    isTransfer &&
    Boolean(input.values['ledger']) &&
    (id === 'dasymetric-redistribution' || input.values['mode'] !== 'rate');
  const copiedLayer = isTransfer && !ledger ? getTarget(input, input.values) : input.layer;
  const fields = ledger
    ? id === 'change-of-support'
      ? ['coverage', 'allocated', 'unallocated']
      : ['allocated', 'unallocated']
    : computedFields[id];
  const precisionEntries = ({summary = []}: MapDataset) =>
    summary.filter(({label}) => label === 'grid' || label === 'float32Fields');
  expect(precisionEntries(gpu)).toEqual(getPreservedFieldSummary(copiedLayer, fields) ?? []);
  expect(precisionEntries(cpu)).toEqual(getPreservedFieldSummary(copiedLayer) ?? []);
}

async function compareEngines(id: ToolId, webgpu: ToolImplementation, input: ToolRun) {
  const cpu = [...zoneTools, ...transferTools].find(tool => tool.id === id);
  if (!cpu) throw new Error('Unknown CPU engine ' + id);
  const cpuResult = await cpu.run({...input, device: undefined});
  const gpuResult = await webgpu.run(input);
  expect(gpuResult.source).toContain('WebGPU');
  checkPrecision(id, input, cpuResult, gpuResult);
  expect(gpuResult.features.map(feature => feature.geometry)).toEqual(
    cpuResult.features.map(feature => feature.geometry)
  );
  return [cpuResult, gpuResult] as const;
}

test('zone distributions keep both owners on shared edges and exclude missing values from quantiles', async () => {
  const zones = layer(
    'Zones',
    [rectangle(0, 0, 1, 1), rectangle(1, 0, 2, 1), rectangle(2, 0, 3, 1)],
    [
      {
        label: 'grid',
        value: JSON.stringify({
          width: 3,
          height: 1,
          firstCenter: [0.5, 0.5],
          spacing: [1, 1],
          float32Cells: {value: [0]}
        })
      }
    ]
  );
  const samples = layer('Samples', [point(0.5, 0.5, 2), point(1, 0.5, 4), point(1.5, 0.5, null)]);
  const input = await getInput(zones, samples, {lower: 25, upper: 75});
  const [cpu, gpu] = await compareEngines('distribution-by-zone', distributionByZone, input);
  expect(properties(gpu)).toEqual(properties(cpu));
  expect(properties(gpu)).toMatchObject([
    {count: 2, validCount: 2, lowerQuantile: 2.5, median: 3, upperQuantile: 3.5},
    {count: 2, validCount: 1, median: 4},
    {count: 0, validCount: 0, median: null}
  ]);
  const [emptyCpu, emptyGpu] = await compareEngines('distribution-by-zone', distributionByZone, {
    ...input,
    rows: []
  });
  expect(emptyGpu.features).toEqual(emptyCpu.features);
}, 60_000);

test('zone distribution exposes float32 changes to edge membership and quantiles', async () => {
  const zones = layer('Zones', [rectangle(0, 0, 1, 1), rectangle(1, 0, 2, 1)]);
  const samples = layer('Samples', [point(0.5, 0.5, 0.1), point(1 + Number.EPSILON, 0.5, 0.1)]);
  const input = await getInput(zones, samples, {lower: 25, upper: 75});
  const [cpu, gpu] = await compareEngines('distribution-by-zone', distributionByZone, input);
  expect(properties(cpu).map(feature => feature['count'])).toEqual([1, 1]);
  expect(properties(gpu).map(feature => feature['count'])).toEqual([2, 1]);
  expect(properties(cpu)[0]['median']).toBe(0.1);
  expect(properties(gpu)[0]['median']).toBe(Math.fround(0.1));
}, 60_000);

test('catchments use the same boundary cells, demand counts, first-row ties and equal cell weights', async () => {
  const facilities = layer('Facilities', [point(0, 1, null), point(3, -1, null)]);
  const demand = layer('Demand', [
    point(0, -1.5, null),
    point(3, 1.5, null),
    point(1, 0.5, 2),
    point(1.5, 0.25, 4),
    point(0.1, 1.25, 9),
    point(3, -1, 8)
  ]);
  const input = await getInput(facilities, demand, {resolution: 3, surface: true});
  const [cpu, gpu] = await compareEngines(
    'straight-line-catchments',
    straightLineCatchments,
    input
  );
  expect(properties(gpu)).toEqual(properties(cpu));
  expect(properties(gpu)[4]).toMatchObject({observationCount: 2, cellMean: 3});
  expect(properties(gpu)[0]).toMatchObject({observationCount: 1, cellMean: 9});
  expect(properties(gpu)[1]).toMatchObject({observationCount: 0, cellMean: null});
  const [cpuTotals, gpuTotals] = await compareEngines(
    'straight-line-catchments',
    straightLineCatchments,
    {...input, values: {...input.values, surface: false}}
  );
  expect(properties(gpuTotals)).toEqual(properties(cpuTotals));
  expect(properties(gpuTotals)[0]).toMatchObject({occupiedCells: 2, occupiedMean: 6});
  expect(
    properties(gpuTotals).reduce((count, value) => count + Number(value['allocatedCells']), 0)
  ).toBe(9);
  await expect(straightLineCatchments.run({...input, rows: []})).rejects.toThrow(
    /at least one facility/
  );
}, 60_000);

test('a near tie can round to a first-facility tie and catchment means use float32', async () => {
  const facilities = layer('Facilities', [point(0.5, 0, null), point(1.5, 1, null)]);
  const demand = layer('Demand', [
    point(0, -1.5, null),
    point(3 + 1e-8, 1.5, null),
    point(1.5, 0, 0.1)
  ]);
  const input = await getInput(facilities, demand, {resolution: 3, surface: true});
  const [cpu, gpu] = await compareEngines(
    'straight-line-catchments',
    straightLineCatchments,
    input
  );
  expect(properties(cpu)[4]).toMatchObject({facilityNumber: 2, cellMean: 0.1});
  expect(properties(gpu)[4]).toMatchObject({facilityNumber: 1, cellMean: Math.fround(0.1)});
}, 60_000);

test('change of support transfers totals, normalizes rates by source shares and publishes a source ledger', async () => {
  const source = layer('Sources', [rectangle(0, -1, 1, 1, 10), rectangle(1, -1, 4, 1, 40)]);
  const target = layer('Targets', [rectangle(0, -1, 2, 1)]);
  const input = await getInput(source, target, {mode: 'total'});
  for (const mode of ['total', 'rate']) {
    const [cpu, gpu] = await compareEngines('change-of-support', changeOfSupport, {
      ...input,
      values: {...input.values, mode}
    });
    const expected = mode === 'rate' ? 17.5 : 10 + 40 / 3;
    compareNumber(properties(cpu)[0]['transferred'], expected, 1e-8);
    compareNumber(properties(gpu)[0]['transferred'], expected, 1e-3);
    compareNumber(properties(gpu)[0]['coverage'], 1, 1e-5);
  }
  const [cpuLedger, gpuLedger] = await compareEngines('change-of-support', changeOfSupport, {
    ...input,
    values: {...input.values, ledger: true}
  });
  for (const field of ['coverage', 'allocated', 'unallocated'])
    compareNumber(properties(gpuLedger)[1][field], Number(properties(cpuLedger)[1][field]), 1e-3);
  const [emptyCpu, emptyGpu] = await compareEngines('change-of-support', changeOfSupport, {
    ...input,
    rows: []
  });
  expect(properties(emptyGpu)).toEqual(properties(emptyCpu));

  const missing = layer('Missing source', [
    rectangle(0, -1, 1, 1, 10),
    {
      ...rectangle(1, -1, 4, 1),
      properties: {value: null}
    }
  ]);
  const missingInput = await getInput(missing, target, {mode: 'total'});
  await expect(changeOfSupport.run(missingInput)).rejects.toThrow(/missing source values/);
}, 60_000);

test('change of support can miss overlaps between raster cell centers', async () => {
  const source = layer('Source', [rectangle(0, -1, 2, 1, 100)]);
  const target = layer('Targets', [rectangle(0, -1, 1, 1), rectangle(1.001, -1, 1.002, 1)]);
  const input = await getInput(source, target, {mode: 'total'});
  const [cpu, gpu] = await compareEngines('change-of-support', changeOfSupport, input);
  compareNumber(properties(gpu)[0]['transferred'], 50, 1e-3);
  expect(Number(properties(cpu)[1]['transferred'])).toBeGreaterThan(0);
  expect(properties(gpu)[1]).toMatchObject({transferred: 0, coverage: 0});

  const thin = layer('Thin source', [rectangle(1.001, -1, 1.002, 1, 100)]);
  const wide = layer('Wide target', [rectangle(0, -1, 2, 1)]);
  const thinInput = await getInput(thin, wide, {mode: 'total'});
  await expect(changeOfSupport.run(thinInput)).rejects.toThrow(/no WebGPU raster cell center/);
}, 60_000);

test('density transfer retains the first target on a shared cell center and reports source shares', async () => {
  const source = layer('Source', [rectangle(0, -1, 2, 1, 100)]);
  const target = layer('Targets', [rectangle(0, -1, 0.5, 1), rectangle(0.5, -1, 2, 1)]);
  const density = layer('Density', [
    point(0.5, 0.5, 1),
    point(1.5, 0.5, 3),
    point(0.5, -0.5, 1),
    point(1.5, -0.5, 3)
  ]);
  const input = await getInput(source, target, {ancillary: density.id, density: 'value'}, density);
  const [cpu, gpu] = await compareEngines(
    'dasymetric-redistribution',
    dasymetricRedistribution,
    input
  );
  for (const [row, expected] of [25, 75].entries()) {
    compareNumber(properties(cpu)[row]['transferred'], expected, 1e-8);
    compareNumber(properties(gpu)[row]['transferred'], expected, 1e-3);
    compareNumber(properties(gpu)[row]['sourceShares'], expected / 100, 1e-5);
  }
  const [, gpuLedger] = await compareEngines(
    'dasymetric-redistribution',
    dasymetricRedistribution,
    {
      ...input,
      values: {...input.values, ledger: true}
    }
  );
  expect(properties(gpuLedger)[0]['coverage']).toBe(1);
  compareNumber(properties(gpuLedger)[0]['allocated'], 100, 1e-3);
  compareNumber(properties(gpuLedger)[0]['unallocated'], 0, 1e-3);
  const [emptyCpu, emptyGpu] = await compareEngines(
    'dasymetric-redistribution',
    dasymetricRedistribution,
    {...input, rows: []}
  );
  expect(properties(emptyGpu)).toEqual(properties(emptyCpu));

  const nearBoundary = 0.5 - Number.EPSILON;
  const roundedTargets = layer('Rounded target boundary', [
    rectangle(0, -1, nearBoundary, 1),
    rectangle(nearBoundary, -1, 2, 1)
  ]);
  const roundedInput = await getInput(
    source,
    roundedTargets,
    {ancillary: density.id, density: 'value'},
    density
  );
  const [exact, rounded] = await compareEngines(
    'dasymetric-redistribution',
    dasymetricRedistribution,
    roundedInput
  );
  expect(properties(exact)[0]['transferred']).toBe(0);
  compareNumber(properties(rounded)[0]['transferred'], 25, 1e-3);

  const missing = layer('Missing density', [
    point(0.5, 0.5, null),
    point(1.5, 0.5, 3),
    point(0.5, -0.5, 1),
    point(1.5, -0.5, 3)
  ]);
  const missingInput = await getInput(
    source,
    target,
    {ancillary: missing.id, density: 'value'},
    missing
  );
  await expect(dasymetricRedistribution.run(missingInput)).rejects.toThrow(
    /finite, nonnegative density/
  );
}, 60_000);

test('density fractions in partial cells approximate spherical polygon overlap', async () => {
  const source = layer('Source', [rectangle(0, 0, 2, 60, 100)]);
  const target = layer('Targets', [rectangle(0, 40, 2, 80), rectangle(0, 0, 2, 40)]);
  const density = layer('Density', [
    point(0.5, 60, 1),
    point(1.5, 60, 1),
    point(0.5, 20, 1),
    point(1.5, 20, 1)
  ]);
  const input = await getInput(source, target, {ancillary: density.id, density: 'value'}, density);
  const [cpu, gpu] = await compareEngines(
    'dasymetric-redistribution',
    dasymetricRedistribution,
    input
  );
  const sine = (degrees: number) => Math.sin((degrees * Math.PI) / 180);
  const cpuExpected = (100 * (sine(60) - sine(40))) / sine(60);
  const gpuExpected = (100 * (sine(80) - sine(40))) / (sine(80) + sine(40));
  compareNumber(properties(cpu)[0]['transferred'], cpuExpected, 1e-8);
  compareNumber(properties(gpu)[0]['transferred'], gpuExpected, 1e-3);
  expect(cpuExpected - gpuExpected).toBeGreaterThan(4);

  const outside = layer('Source extending beyond the grid', [rectangle(0, -10, 2, 60, 100)]);
  const outsideInput = await getInput(
    outside,
    target,
    {ancillary: density.id, density: 'value'},
    density
  );
  await expect(dasymetricRedistribution.run(outsideInput)).rejects.toThrow(
    /Choose CPU for partial grid coverage/
  );
}, 60_000);

test('percentile rounding moves interpolation across a large gap in the sample', async () => {
  const zones = layer('Zone', [rectangle(0, 0, 1, 1)]);
  const samples = layer(
    'Samples',
    Array.from({length: 101}, (_, index) => point(0.5, 0.5, index < 16 ? 0 : 1_000_000))
  );
  const input = await getInput(zones, samples, {lower: 15, upper: 75});
  const [cpu, gpu] = await compareEngines('distribution-by-zone', distributionByZone, input);
  expect(properties(cpu)[0]['lowerQuantile']).toBe(0);
  expect(properties(gpu)[0]['lowerQuantile']).toBe(0.95367431640625);
}, 60_000);

test('a fully covered source total transfers at float32 precision on WebGPU', async () => {
  const source = layer('Source', [rectangle(0, 0, 1, 1, 16_777_217)]);
  const target = layer('Target', [rectangle(0, 0, 1, 1)]);
  const input = await getInput(source, target, {mode: 'total'});
  const [cpu, gpu] = await compareEngines('change-of-support', changeOfSupport, input);
  expect(properties(cpu)[0]['transferred']).toBe(16_777_217);
  expect(properties(gpu)[0]).toMatchObject({transferred: Math.fround(16_777_217), coverage: 1});
}, 60_000);

test('both transfer engines accept exact touches and reject overlaps that disappear when packed', async () => {
  const touching = layer('Touching', [rectangle(0, 0, 1, 1, 10), rectangle(1, 0.25, 2, 0.75, 10)]);
  const overlapping = layer('Overlapping', [
    rectangle(0, 0, 1, 1, 10),
    rectangle(0.99999999, 0.25, 2, 0.75, 10)
  ]);
  const target = layer('Target', [rectangle(0, 0, 2, 1)]);
  const density = layer('Density', [
    point(0.5, 0.75, 1),
    point(1.5, 0.75, 1),
    point(0.5, 0.25, 1),
    point(1.5, 0.25, 1)
  ]);
  const settings = {mode: 'total', ancillary: density.id, density: 'value'};
  const input = await getInput(touching, target, settings, density);
  const overlapInput = await getInput(overlapping, target, settings, density);
  for (const [id, engine] of [
    ['change-of-support', changeOfSupport],
    ['dasymetric-redistribution', dasymetricRedistribution]
  ] as const) {
    const [cpu, gpu] = await compareEngines(id, engine, input);
    expect(properties(cpu)[0]['transferred']).toBeCloseTo(20);
    compareNumber(properties(gpu)[0]['transferred'], 20, 1e-3);
    await expect(engine.run(overlapInput)).rejects.toThrow(
      /boundary coordinates coincide.*Choose CPU/
    );
  }
}, 60_000);

test('a source covering the full decimal density grid transfers all mass', async () => {
  const source = layer('Source', [rectangle(0, 0, 0.3, 0.2, 20)]);
  const target = layer('Target', [rectangle(0, 0, 0.3, 0.2)]);
  const density = layer(
    'Decimal density',
    [0.15, 0.05].flatMap(latitude =>
      [0.05, 0.15, 0.25].map(longitude => point(longitude, latitude, 1))
    )
  );
  const input = await getInput(source, target, {ancillary: density.id, density: 'value'}, density);
  const [cpu, gpu] = await compareEngines(
    'dasymetric-redistribution',
    dasymetricRedistribution,
    input
  );
  expect(properties(cpu)[0]['transferred']).toBeCloseTo(20);
  compareNumber(properties(gpu)[0]['transferred'], 20, 1e-3);
  compareNumber(properties(gpu)[0]['sourceShares'], 1, 1e-5);
}, 60_000);
