// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import * as hexagons from 'h3-js';
import {expect, it} from 'vitest';
import {readNumericAttribute, type MapFeature} from '../src/map/features';
import {executeTool} from '../src/workspace/processing/execution';
import {hexagonTools} from '../src/workspace/processing/motion-h3';
import cellFlows, {
  assembleH3FlowAudit,
  assembleH3FlowBorders,
  packH3Flows
} from '../src/workspace/processing/gpu/cell-flow-topology';
import {
  createH3OutputCheck,
  readCellBoundary,
  readCellKey,
  writeCellKey
} from '../src/workspace/processing/gpu/gm-3-cells';
import aggregate, {
  assembleH3Bins,
  packH3Observations
} from '../src/workspace/processing/gpu/h3-aggregate';
import type {ToolRun} from '../src/workspace/processing/types';
import {createLayer} from '../src/workspace/session';

const device = {
  limits: {maxBufferSize: 128 * 1024 ** 2, maxStorageBufferBindingSize: 128 * 1024 ** 2}
} as Device;
const first = '81083ffffffffff';
const second = '81093ffffffffff';

function input(features: MapFeature[], values: ToolRun['values']): ToolRun {
  const layer = createLayer({name: 'Fixture', features}, 'fixture');
  return {
    layer,
    rows: features.map((_, row) => row),
    kind: layer.kind,
    layers: [layer],
    values,
    signal: new AbortController().signal
  };
}

function pair(origin: unknown, destination: unknown, flow: unknown): MapFeature {
  return {
    type: 'Feature',
    geometry: {type: 'Point', coordinates: [0, 0]},
    properties: {origin, destination, flow}
  };
}

const flowValues = {origin: 'origin', destination: 'destination', flow: 'flow'};

function keyWords(cells: string[]) {
  const words = new Uint32Array(cells.length * 2);
  cells.forEach((cell, row) => writeCellKey(words, row, cell));
  return words;
}

it('packs absolute longitude and latitude, repeated measurements, and missing weights', () => {
  const run = input(
    [
      {
        type: 'Feature',
        geometry: {
          type: 'MultiPoint',
          coordinates: [
            [150.123456789, 10],
            [150.12345679, 10]
          ]
        },
        properties: {weight: '2.25'}
      },
      {
        type: 'Feature',
        geometry: {type: 'Point', coordinates: [-100, 44]},
        properties: {weight: null}
      }
    ],
    {weight: 'weight'}
  );
  const packed = packH3Observations(run, device, 'weight');
  expect([...packed.positions]).toEqual([
    Math.fround(150.123456789),
    10,
    Math.fround(150.12345679),
    10,
    -100,
    44
  ]);
  expect([...packed.measurements!]).toEqual([2.25, 2.25, NaN]);
  expect(packed.validCount).toBe(2);
  expect(packed.capacity).toBe(3);

  const largeText = '9007199254740992';
  const sharedPolicy = Math.fround(readNumericAttribute(largeText));
  const textRun = input([pair(first, second, largeText)], {weight: 'flow'});
  expect([...packH3Observations(textRun, device, 'flow').measurements!]).toEqual([sharedPolicy]);
  expect([
    ...packH3Flows(input([pair(first, second, largeText)], flowValues), device).amounts
  ]).toEqual([sharedPolicy]);

  const overRange = input([pair(first, second, 1e40)], {weight: 'flow'});
  expect(() => packH3Observations(overRange, device, 'flow')).toThrow(/float32 range.*CPU/);
});

it('checks point, pair, binding, byte, and direct-scan capacity before GPU allocation', () => {
  const run = input([pair(first, second, 1)], flowValues);
  const tooManyRows = {...run, rows: new Array<number>(250_001).fill(0)};
  expect(() => packH3Observations(tooManyRows, device, '')).toThrow(
    /250,000 selected rows or positions/
  );
  expect(() => packH3Flows(tooManyRows, device)).toThrow(/250,000 selected pairs/);
  const tightDevice = {limits: {maxBufferSize: 64, maxStorageBufferBindingSize: 64}} as Device;
  expect(() => packH3Observations(run, tightDevice, '')).toThrow(
    /64-byte WebGPU storage binding limit/
  );
  const weighted = {...run, rows: new Array<number>(220_000).fill(0)};
  expect(() => packH3Observations(weighted, device, 'flow')).toThrow(
    /128 MiB WebGPU working budget/
  );
  const distinctCells = hexagons.cellToChildren(hexagons.getRes0Cells()[0], 5).slice(0, 3200);
  const flows = input(
    distinctCells.map(cell => pair(cell, distinctCells[0], 1)),
    flowValues
  );
  expect(() => packH3Flows(flows, device)).toThrow(
    /64,000,000 WebGPU cell and edge pair-scan limit/
  );
});

it('packs exact H3 keys and retains audit diagnostics for rejected rows', () => {
  const run = input(
    [
      pair(first.toUpperCase(), second, 0),
      pair(Number.parseInt(first, 16), second, 3),
      pair(first, 'invalid', 3),
      pair(first, hexagons.getRes0Cells()[0], 3),
      pair(first, second, null),
      pair(second, first, -1e-50)
    ],
    flowValues
  );
  const packed = packH3Flows(run, device);
  expect([...packed.words]).toEqual([0xffffffff, 0x081083ff, 0xffffffff, 0x081093ff]);
  expect(readCellKey(packed.words, 0)).toBe(first);
  expect([...packed.origins]).toEqual([0, 0xffffffff, 0, 0, 0, 1]);
  expect([...packed.destinations]).toEqual([1, 1, 0xffffffff, 0xffffffff, 1, 0]);
  expect([...packed.amounts]).toEqual([0, 3, 3, 3, NaN, -(2 ** -126)]);
  expect(packed.endpoints[3].destination?.resolution).toBe(0);
  expect(packH3Flows(run, device)).toBe(packed);
  const neighbors = new Uint32Array(24);
  writeCellKey(neighbors, 4, second);
  writeCellKey(neighbors, 7, first);
  expect(
    assembleH3FlowAudit(run, packed, Uint32Array.of(1, 0, 0, 0, 0, 0), neighbors).map(
      feature => feature.properties['flowStatus']
    )
  ).toEqual([
    'Neighbors',
    'Invalid origin',
    'Invalid destination',
    'Different resolutions',
    'Invalid flow',
    'Invalid flow'
  ]);
});

it('assembles a zero-flow shared edge once, using the canonical direction and GPU vertices', () => {
  const run = input([pair(second, first, 0), pair(first, second, 0)], flowValues);
  const packed = packH3Flows(run, device);
  const neighbors = new Uint32Array(24);
  writeCellKey(neighbors, 1, first);
  writeCellKey(neighbors, 8, second);
  const boundaries = new Float32Array(72);
  boundaries.set([4, 5, 6, 7, 8, 9], 8 * 6);
  const counts = new Uint32Array(12);
  counts[8] = 3;
  expect(
    assembleH3FlowBorders(
      packed,
      Uint32Array.of(1, 1),
      neighbors,
      new Float32Array(12),
      boundaries,
      counts
    )
  ).toEqual([
    {
      type: 'Feature',
      geometry: {
        type: 'LineString',
        coordinates: [
          [4, 5],
          [6, 7],
          [8, 9]
        ]
      },
      properties: {first, second, firstToSecond: 0, secondToFirst: 0, exchange: 0, netToSecond: 0}
    }
  ]);
  expect(() =>
    assembleH3FlowBorders(
      packed,
      Uint32Array.of(1, 1),
      neighbors,
      new Float32Array(12),
      boundaries,
      counts,
      createH3OutputCheck({...run, outputLimits: {cells: 12}})
    )
  ).toThrow(/12-cell output budget/);
});

it('checks the selected audit rows and their published fields before allocating a graph', async () => {
  const borrowed = {...device, type: 'webgpu'} as Device;
  const run = input([pair(first, second, 1), pair(second, first, 2)], {
    ...flowValues,
    product: 'audit'
  });
  const constrained = {...run, device: borrowed, outputLimits: {rows: 1}};
  await expect(cellFlows.run(constrained)).rejects.toThrow(/1-row output budget/);
  const constrainedFields = {...constrained, outputLimits: {cells: 21}};
  await expect(cellFlows.run(constrainedFields)).rejects.toThrow(/21-cell output budget/);
});

it('assembles bins in selection order, keeps missing weights null and closes only polygon rings', () => {
  const boundaries = new Float32Array(40);
  boundaries.set([4, 5, 6, 7, 8, 5]);
  boundaries.set([11, 12, 13, 14, 15, 12], 20);
  const features = assembleH3Bins(
    1,
    Float32Array.of(1, 0),
    keyWords([first, second]),
    Uint32Array.of(1, 2),
    boundaries,
    Uint32Array.of(3, 3),
    {keys: keyWords([first]), counts: Uint32Array.of(1), sums: Uint32Array.of(5, 0), sumScale: 2}
  );
  expect(features.map(feature => feature.properties)).toEqual([
    {cell: second, resolution: 1, count: 2, validCount: 0, sum: null, mean: null},
    {cell: first, resolution: 1, count: 1, validCount: 1, sum: 2.5, mean: 2.5}
  ]);
  expect(features[0].geometry).toEqual({
    type: 'Polygon',
    coordinates: [
      [
        [11, 12],
        [13, 14],
        [15, 12],
        [11, 12]
      ]
    ]
  });
  expect(() => readCellBoundary(Float32Array.of(179, 0, -179, 0), 0, 2, 3, false)).toThrow(
    /date line/
  );
  expect(() => readCellBoundary(boundaries, 0, 11, 10, true)).toThrow(/incomplete H3 boundary/);
});

it('requires a borrowed device and honors an already aborted signal', async () => {
  const run = input([pair(first, second, 1)], flowValues);
  for (const engine of [aggregate, cellFlows]) {
    await expect(engine.run(run)).rejects.toThrow(/shared WebGPU device/);
    await expect(
      engine.run({...run, signal: AbortSignal.abort(new Error('Cancelled before submission'))})
    ).rejects.toThrow('Cancelled before submission');
  }
});

it('rejects a resolution-15 shared edge that collapses after float32 conversion', () => {
  const origin = '8f283082800b669';
  const destination = '8f28308280e5936';
  const directed = hexagons.cellsToDirectedEdge(origin, destination);
  const original = hexagons.directedEdgeToBoundary(directed, true);
  expect(original[0]).not.toEqual(original[1]);
  const positions = Float32Array.from(original.flat());
  expect([...positions.slice(0, 2)]).toEqual([...positions.slice(2, 4)]);
  const packed = packH3Flows(input([pair(origin, destination, 17)], flowValues), device);
  const neighbors = new Uint32Array(24);
  const boundaries = new Float32Array(72);
  const counts = new Uint32Array(12);
  writeCellKey(neighbors, 0, destination);
  writeCellKey(neighbors, 6, origin);
  boundaries.set(positions);
  counts[0] = 2;
  expect(() =>
    assembleH3FlowBorders(
      packed,
      Uint32Array.of(1),
      neighbors,
      Float32Array.of(17, 0, 0, 0, 0, 0, 0),
      boundaries,
      counts
    )
  ).toThrow(/collapsed at float32 precision.*CPU engine/);
  expect(() => readCellBoundary(Float32Array.of(1, 1, 2, 2, 1, 1), 0, 3, 3, false)).toThrow(
    /collapsed at float32 precision.*CPU engine/
  );
  expect(() => readCellBoundary(Float32Array.of(1, 1, 2, 2, 3, 3), 0, 3, 10, true)).toThrow(
    /collapsed at float32 precision.*CPU engine/
  );
});

it('falls back automatically for mixed-resolution flow audits and an oversized flow scan', async () => {
  const cpu = hexagonTools.find(tool => tool.id === 'cell-flow-topology')!;
  const tool = {
    ...cpu,
    engine: 'WebGPU' as const,
    engines: {CPU: {run: cpu.run}, WebGPU: cellFlows}
  };
  const borrowed = {...device, type: 'webgpu'} as Device;
  const coarse = hexagons.latLngToCell(37.7, -122.4, 0);
  const mixed = input([pair(first, second, 1), pair(coarse, coarse, 2)], {
    ...flowValues,
    product: 'audit'
  });
  const cells = hexagons.cellToChildren(coarse, 5).slice(0, 3200);
  const expensive = input(
    cells.map(cell => pair(cell, cells[0], 1)),
    {...flowValues, product: 'cells'}
  );
  for (const [run, count] of [
    [mixed, 2],
    [expensive, 3200]
  ] as const) {
    const result = await executeTool(tool, {...run, device: borrowed});
    expect(result.summary?.[0]).toEqual({label: 'Engine', value: 'CPU'});
    expect(result.features).toHaveLength(count);
    await expect(executeTool(tool, {...run, device: borrowed, engine: 'WebGPU'})).rejects.toThrow(
      /does not support these inputs on WebGPU/
    );
  }
});

it('falls back automatically for an H3 weight outside float32 and for a limited device', async () => {
  const cpu = hexagonTools.find(tool => tool.id === 'h3-aggregate')!;
  const tool = {
    ...cpu,
    engine: 'WebGPU' as const,
    engines: {CPU: {run: cpu.run}, WebGPU: aggregate}
  };
  const large = input([pair(first, second, 1e40)], {resolution: 0, weight: 'flow'});
  const finite = input([pair(first, second, 1)], {resolution: 0, weight: 'flow'});
  const borrowed = {...device, type: 'webgpu'} as Device;
  const limited = {
    type: 'webgpu',
    limits: {maxBufferSize: 64, maxStorageBufferBindingSize: 64}
  } as Device;
  for (const [run, activeDevice, total] of [
    [large, borrowed, 1e40],
    [finite, limited, 1]
  ] as const) {
    const result = await executeTool(tool, {...run, device: activeDevice});
    expect(result.summary?.[0]).toEqual({label: 'Engine', value: 'CPU'});
    expect(result.features[0].properties['sum']).toBe(total);
    await expect(
      executeTool(tool, {...run, device: activeDevice, engine: 'WebGPU'})
    ).rejects.toThrow(/does not support these inputs on WebGPU/);
  }
});
