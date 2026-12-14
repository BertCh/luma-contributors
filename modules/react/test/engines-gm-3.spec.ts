// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {cellToLatLng, latLngToCell} from 'h3-js';
import {expect, it, vi} from 'vitest';
import type {MapFeature} from '../src/map/features';
import {compileAttributeQuery} from '../src/workspace/attributes';
import {executeTool} from '../src/workspace/processing/execution';
import cellFlows from '../src/workspace/processing/gpu/cell-flow-topology';
import aggregate from '../src/workspace/processing/gpu/h3-aggregate';
import {hexagonTools} from '../src/workspace/processing/motion-h3';
import type {ToolRun} from '../src/workspace/processing/types';
import {createLayer, type MapLayer} from '../src/workspace/session';

const FIRST_CELL = '81083ffffffffff';
const SECOND_CELL = '81093ffffffffff';
const DISTANT_CELL = latLngToCell(-55, 25, 1);
const GEOMETRY_TOLERANCE_DEGREES = 0.0003;

async function requireTestDevice() {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('A WebGPU test device is required.');
  return device;
}

function input(device: Device, features: MapFeature[], values: ToolRun['values']): ToolRun {
  const layer = createLayer({name: 'Fixture', features}, 'fixture');
  return {
    layer,
    rows: features.map((_, row) => row),
    kind: layer.kind,
    layers: [layer],
    values,
    signal: new AbortController().signal,
    device
  };
}

function center(cell: string) {
  const [latitude, longitude] = cellToLatLng(cell);
  return [longitude, latitude];
}

function point(coordinates: number[], weight: number | null): MapFeature {
  return {type: 'Feature', geometry: {type: 'Point', coordinates}, properties: {weight}};
}

function pair(origin: string, destination: string, flow: number | null): MapFeature {
  return {
    type: 'Feature',
    geometry: {type: 'Point', coordinates: [0, 0]},
    properties: {origin, destination, flow}
  };
}

function compareGeometry(actual: MapFeature, expected: MapFeature) {
  expect(actual.geometry.type).toBe(expected.geometry.type);
  const actualCoordinates = actual.geometry.coordinates.flat(Infinity) as number[];
  const expectedCoordinates = expected.geometry.coordinates.flat(Infinity) as number[];
  expect(actualCoordinates).toHaveLength(expectedCoordinates.length);
  for (const [index, value] of actualCoordinates.entries())
    expect(Math.abs(value - expectedCoordinates[index])).toBeLessThan(GEOMETRY_TOLERANCE_DEGREES);
}

const aggregateOnCPU = hexagonTools.find(tool => tool.id === 'h3-aggregate')!.run;
const flowsOnCPU = hexagonTools.find(tool => tool.id === 'cell-flow-topology')!.run;
const flowFields = {origin: 'origin', destination: 'destination', flow: 'flow'};

it('bins multipoints, keeps missing weights, and preserves every pentagon distortion vertex', async () => {
  const device = await requireTestDevice();
  const destroy = vi.spyOn(device, 'destroy');
  try {
    const run = input(
      device,
      [
        {
          type: 'Feature',
          geometry: {type: 'MultiPoint', coordinates: [center(SECOND_CELL), center(FIRST_CELL)]},
          properties: {weight: 2.25}
        },
        point(center(FIRST_CELL), 4.25),
        point(center(FIRST_CELL), null),
        point(center(DISTANT_CELL), null),
        point(center(SECOND_CELL), null)
      ],
      {resolution: 1, weight: 'weight'}
    );
    const cpu = await aggregateOnCPU(run);
    const gpu = await aggregate.run(run);
    expect(gpu.source).toContain('WebGPU (GPUPointToCell, GPUCellAggregation, GPUCellGeometry)');
    expect(gpu.summary).toEqual(cpu.summary);
    expect(gpu.style).toEqual(cpu.style);
    expect(gpu.features.map(feature => feature.properties)).toEqual([
      {cell: SECOND_CELL, resolution: 1, count: 2, validCount: 1, sum: 2.25, mean: 2.25},
      {cell: FIRST_CELL, resolution: 1, count: 3, validCount: 2, sum: 6.5, mean: 3.25},
      {cell: DISTANT_CELL, resolution: 1, count: 1, validCount: 0, sum: null, mean: null}
    ]);
    expect(gpu.features.map(feature => feature.properties)).toEqual(
      cpu.features.map(feature => feature.properties)
    );
    gpu.features.forEach((feature, row) => compareGeometry(feature, cpu.features[row]));
    expect(gpu.features[1].geometry.coordinates[0]).toHaveLength(11);
    expect(gpu.features[1].geometry).not.toEqual(cpu.features[1].geometry);
    const unweighted = {...run, values: {resolution: 1}};
    expect((await aggregate.run(unweighted)).features.map(feature => feature.properties)).toEqual(
      (await aggregateOnCPU(unweighted)).features.map(feature => feature.properties)
    );
    const empty = await aggregate.run({...run, rows: []});
    expect(empty.features).toEqual((await aggregateOnCPU({...run, rows: []})).features);
    expect(empty.source).toContain('WebGPU selected · skipped empty selection');
    expect(destroy).not.toHaveBeenCalled();
  } finally {
    destroy.mockRestore();
  }
}, 120000);

it('assigns an H3 boundary position after float32 rounding and exposes quantization in totals', async () => {
  const device = await requireTestDevice();
  const boundary = input(device, [point([-122.41947152920521, 37.77482817174204], null)], {
    resolution: 12
  });
  const cpu = await aggregateOnCPU(boundary);
  const gpu = await aggregate.run(boundary);
  expect(cpu.features[0].properties['cell']).toBe('8c283082800bbff');
  expect(gpu.features[0].properties['cell']).toBe('8c283082800b3ff');
  expect(gpu.features[0].properties['count']).toBe(1);
  const weighted = input(
    device,
    [
      point(center(FIRST_CELL), 2 ** 26),
      point(center(FIRST_CELL), -(2 ** 26)),
      point(center(FIRST_CELL), 1e-12)
    ],
    {resolution: 1, weight: 'weight'}
  );
  expect((await aggregateOnCPU(weighted)).features[0].properties['sum']).toBe(1e-12);
  expect((await aggregate.run(weighted)).features[0].properties).toMatchObject({
    validCount: 3,
    sum: 0,
    mean: 0
  });
  const seam = input(device, [point([179.999, 0], null)], {resolution: 3});
  await expect(aggregateOnCPU(seam)).rejects.toThrow(/date line/);
  await expect(aggregate.run(seam)).rejects.toThrow(/date line/);
}, 120000);

it('matches cell totals, bidirectional borders and original audit rows for H3 flows', async () => {
  const device = await requireTestDevice();
  const rows = [
    pair(SECOND_CELL, FIRST_CELL, 4),
    pair(FIRST_CELL.toUpperCase(), SECOND_CELL, 2),
    pair(FIRST_CELL, SECOND_CELL, 3),
    pair(FIRST_CELL, FIRST_CELL, 11),
    pair(FIRST_CELL, DISTANT_CELL, 7),
    pair(FIRST_CELL, SECOND_CELL, null),
    pair(FIRST_CELL, latLngToCell(10, 10, 1), -2),
    pair(FIRST_CELL, latLngToCell(0, 0, 0), 5),
    pair('invalid', SECOND_CELL, 8)
  ];
  for (const product of ['cells', 'borders', 'audit']) {
    const run = input(device, rows, {...flowFields, product});
    const cpu = await flowsOnCPU(run);
    const gpu = await cellFlows.run(run);
    expect(gpu.source).toContain('WebGPU (addCellFlowTopologyRecipe');
    const visibleSummary = gpu.summary?.filter(entry => entry.label !== 'float32Fields');
    expect(visibleSummary).toEqual([
      {label: 'Valid pairs', value: 5},
      {label: 'Rejected pairs', value: 4},
      {label: 'Distinct cells', value: 3}
    ]);
    expect(visibleSummary).toEqual(cpu.summary);
    expect(gpu.style).toEqual(cpu.style);
    expect(gpu.features.map(feature => feature.properties)).toEqual(
      cpu.features.map(feature => feature.properties)
    );
    gpu.features.forEach((feature, row) => compareGeometry(feature, cpu.features[row]));
    if (product === 'cells') {
      expect(gpu.features.map(feature => feature.properties)).toEqual([
        {cell: SECOND_CELL, resolution: 1, inflow: 5, outflow: 4, balance: 1},
        {cell: FIRST_CELL, resolution: 1, inflow: 15, outflow: 23, balance: -8},
        {cell: DISTANT_CELL, resolution: 1, inflow: 7, outflow: 0, balance: 7}
      ]);
    }
    if (product === 'borders') {
      expect(gpu.features).toHaveLength(1);
      expect(gpu.features[0].properties).toEqual({
        first: FIRST_CELL,
        second: SECOND_CELL,
        firstToSecond: 5,
        secondToFirst: 4,
        exchange: 9,
        netToSecond: 1
      });
      expect(gpu.features[0].geometry.coordinates).toHaveLength(3);
      expect(gpu.features[0].geometry).not.toEqual(cpu.features[0].geometry);
    }
    if (product === 'audit') {
      expect(gpu.features.map(feature => feature.properties['flowStatus'])).toEqual([
        'Neighbors',
        'Neighbors',
        'Neighbors',
        'Same cell',
        'Distant',
        'Invalid flow',
        'Invalid flow',
        'Different resolutions',
        'Invalid origin'
      ]);
    }
  }
  const zero = input(device, [pair(SECOND_CELL, FIRST_CELL, 0)], {
    ...flowFields,
    product: 'borders'
  });
  expect((await cellFlows.run(zero)).features[0].properties).toEqual(
    (await flowsOnCPU(zero)).features[0].properties
  );
}, 120000);

it('preserves the stored precision of H3 directions and inherited audit fields through filtering', async () => {
  const device = await requireTestDevice();
  const run = input(
    device,
    [pair(FIRST_CELL, SECOND_CELL, 0.7), pair(SECOND_CELL, FIRST_CELL, 0.2)],
    {...flowFields, product: 'cells'}
  );
  const grid = {
    width: 2,
    height: 1,
    spacing: [1, 1],
    firstCenter: [0, 0],
    float32Bands: ['gridValue', 'flowStatus'],
    float32Cells: {mixed: [1], invalidFlow: [1]}
  };
  const source = createLayer(
    {
      name: 'Source flows with precision',
      summary: [
        {label: 'grid', value: JSON.stringify(grid)},
        {
          label: 'float32Fields',
          value: JSON.stringify(['reading', 'invalidFlow', 'exchange', 'balance'])
        }
      ],
      features: run.layer.features.map((feature, row) => ({
        ...feature,
        geometry: {type: 'Point', coordinates: [row, 0]},
        properties: {
          ...feature.properties,
          reading: Math.fround(0.7),
          gridValue: Math.fround(0.7),
          mixed: row === 1 ? Math.fround(0.7) : 0.7,
          invalidFlow: Math.fround(0.7),
          flowStatus: Math.fround(0.7),
          exchange: Math.fround(0.7),
          balance: Math.fround(0.7)
        }
      }))
    },
    'source-flow-precision'
  );
  const sourceRun = {...run, layer: source, layers: [source]};
  function matchingRows(
    layer: MapLayer,
    field: string,
    operator: 'atLeast' | 'atMost',
    value: number
  ) {
    const matches = compileAttributeQuery(layer, {match: 'all', rules: [{field, operator, value}]});
    return layer.features.filter((_, row) => matches(row));
  }
  function fieldPrecision(layer: MapLayer) {
    const metadata = layer.summary?.find(entry => entry.label === 'float32Fields')?.value;
    return typeof metadata === 'string' ? JSON.parse(metadata) : undefined;
  }

  const cells = createLayer(await cellFlows.run(sourceRun), 'flow-cells-precision');
  expect(fieldPrecision(cells)).toEqual(['inflow', 'outflow']);
  expect(
    matchingRows(cells, 'inflow', 'atLeast', 0.7).map(feature => feature.properties['cell'])
  ).toEqual([SECOND_CELL]);
  expect(
    matchingRows(cells, 'outflow', 'atLeast', 0.7).map(feature => feature.properties['cell'])
  ).toEqual([FIRST_CELL]);

  const borders = createLayer(
    await cellFlows.run({
      ...sourceRun,
      values: {...flowFields, product: 'borders'}
    }),
    'flow-borders-precision'
  );
  expect(fieldPrecision(borders)).toEqual(['firstToSecond', 'secondToFirst']);
  expect(matchingRows(borders, 'firstToSecond', 'atLeast', 0.7)).toHaveLength(1);
  expect(matchingRows(borders, 'secondToFirst', 'atMost', 0.2)).toHaveLength(1);
  expect(borders.features[0].properties['exchange']).toBe(Math.fround(0.7) + Math.fround(0.2));
  expect(matchingRows(borders, 'exchange', 'atLeast', 0.9)).toHaveLength(0);

  const audit = createLayer(
    await cellFlows.run({
      ...sourceRun,
      rows: [1],
      values: {...flowFields, product: 'audit'}
    }),
    'flow-audit-precision'
  );
  expect(fieldPrecision(audit).sort()).toEqual(['balance', 'exchange', 'gridValue', 'reading']);
  expect(audit.summary?.find(entry => entry.label === 'grid')?.value).toBe(
    JSON.stringify({
      ...grid,
      float32Bands: ['gridValue'],
      float32Cells: {mixed: [1]}
    })
  );
  expect(matchingRows(audit, 'reading', 'atLeast', 0.7)).toHaveLength(1);
  expect(matchingRows(audit, 'gridValue', 'atLeast', 0.7)).toHaveLength(1);
}, 120000);

it('refuses a collapsed fine-resolution H3 border on devices where its vertices coincide', async () => {
  const device = await requireTestDevice();
  const run = input(device, [pair('8f283082800b669', '8f28308280e5936', 17)], {
    ...flowFields,
    product: 'borders'
  });
  const cpu = await flowsOnCPU(run);
  expect(cpu.features).toHaveLength(1);
  const gpu = await Promise.resolve(cellFlows.run(run)).catch((error: unknown) => {
    expect(error).toBeInstanceOf(Error);
    expect((error as Error).message).toMatch(/collapsed at float32 precision.*CPU engine/);
    return undefined;
  });
  if (gpu) {
    // Backends can round these decoded coordinates differently. Any returned edge must be usable.
    expect(gpu.features).toHaveLength(1);
    expect(gpu.features[0].properties).toEqual(cpu.features[0].properties);
    compareGeometry(gpu.features[0], cpu.features[0]);
    const geometry = gpu.features[0].geometry;
    if (geometry.type !== 'LineString') throw new Error('Expected a shared H3 border.');
    expect(geometry.coordinates[0]).not.toEqual(geometry.coordinates.at(-1));
  }
}, 120000);

it('reports float32 flow loss, supports an all-rejected audit, and rejects unsupported mixed audit resolutions', async () => {
  const device = await requireTestDevice();
  const amounts = input(
    device,
    [2 ** 24, 1, 1].map(flow => pair(FIRST_CELL, SECOND_CELL, flow)),
    {...flowFields, product: 'cells'}
  );
  expect((await flowsOnCPU(amounts)).features[0].properties['outflow']).toBe(16_777_218);
  expect((await cellFlows.run(amounts)).features[0].properties['outflow']).toBe(16_777_216);
  const overflow = input(
    device,
    [pair(FIRST_CELL, SECOND_CELL, 3e38), pair(FIRST_CELL, SECOND_CELL, 3e38)],
    {...flowFields, product: 'cells'}
  );
  expect((await flowsOnCPU(overflow)).features[0].properties['outflow']).toBe(6e38);
  await expect(cellFlows.run(overflow)).rejects.toThrow(/total exceeds the float32 range/);

  const invalid = input(device, [pair('invalid', SECOND_CELL, null)], {
    ...flowFields,
    product: 'audit'
  });
  const gpu = await cellFlows.run(invalid);
  const cpu = await flowsOnCPU(invalid);
  expect(gpu.features).toEqual(cpu.features);
  expect(gpu.summary).toEqual(cpu.summary);

  const empty = {...invalid, rows: []};
  await expect(flowsOnCPU(empty)).rejects.toThrow(/No matching H3 flows/);
  await expect(cellFlows.run(empty)).rejects.toThrow(/No matching H3 flows/);

  const coarse = latLngToCell(0, 0, 0);
  const mixed = input(device, [pair(FIRST_CELL, SECOND_CELL, 1), pair(coarse, coarse, 2)], {
    ...flowFields,
    product: 'audit'
  });
  expect((await flowsOnCPU(mixed)).features).toHaveLength(2);
  await expect(cellFlows.run(mixed)).rejects.toThrow(/one H3 resolution.*CPU engine/);
}, 120000);

it('honors cancellation between graph submission and H3 result readback', async () => {
  const device = await requireTestDevice();
  const controller = new AbortController();
  const run = input(device, [point(center(SECOND_CELL), null)], {resolution: 1});
  const progress = vi.fn((fraction: number) => {
    if (fraction >= 0.8) controller.abort(new Error('Cancelled before H3 readback'));
  });
  await expect(aggregate.run({...run, signal: controller.signal, progress})).rejects.toThrow(
    'Cancelled before H3 readback'
  );
  expect(progress).toHaveBeenCalledWith(0.8, 'Reading H3 cells and boundaries');
  expect(device.isLost).toBe(false);
}, 120000);

it('checks actual occupied H3 outputs against workflow limits and reports the selected engine', async () => {
  const device = await requireTestDevice();
  const cpu = hexagonTools.find(tool => tool.id === 'h3-aggregate')!;
  const tool = {
    ...cpu,
    engine: 'WebGPU' as const,
    engines: {CPU: {run: cpu.run}, WebGPU: aggregate}
  };
  const bins = {
    ...input(
      device,
      [
        point(center(FIRST_CELL), null),
        point(center(FIRST_CELL), null),
        point(center(SECOND_CELL), null)
      ],
      {resolution: 1}
    ),
    outputLimits: {rows: 1, cells: 7}
  };
  const result = await executeTool(tool, {...bins, rows: [0, 1]});
  expect(result.features.map(feature => feature.properties['count'])).toEqual([2]);
  expect(result.summary?.[0]).toEqual({label: 'Engine', value: 'WebGPU'});
  await expect(executeTool(tool, bins)).rejects.toThrow(/1-row output budget/);

  const flows = {
    ...input(device, [pair(FIRST_CELL, SECOND_CELL, 1)], {...flowFields, product: 'cells'}),
    outputLimits: {rows: 1}
  };
  await expect(cellFlows.run(flows)).rejects.toThrow(/1-row output budget/);
}, 120000);
