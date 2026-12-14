// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {computeContiguityWeightsOnCPU} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it, vi} from 'vitest';
import {validateMapFeatures, type MapFeature} from '../src/map/features';
import {packMapPolygons} from '../src/map/polygons';
import clip from '../src/workspace/processing/gpu/clip';
import difference from '../src/workspace/processing/gpu/difference';
import dissolve from '../src/workspace/processing/gpu/dissolve';
import intersection from '../src/workspace/processing/gpu/intersection';
import type {ToolRun, ToolValues} from '../src/workspace/processing/types';
import {overlayTools} from '../src/workspace/processing/vector-overlay';
import {createLayer, type MapDataset} from '../src/workspace/session';

const engines = {dissolve, clip, difference, intersection};
type Overlay = keyof typeof engines;
type Properties = MapFeature['properties'];

function rectangle(
  west: number,
  south: number,
  east: number,
  north: number,
  properties: Properties = {}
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
    properties
  };
}

function area({geometry}: MapFeature) {
  const polygons =
    geometry.type === 'Polygon'
      ? [geometry.coordinates]
      : geometry.type === 'MultiPolygon'
        ? geometry.coordinates
        : [];
  return polygons.reduce(
    (total, polygon) =>
      total +
      polygon.reduce((polygonArea, ring, index) => {
        expect(ring.length).toBeGreaterThanOrEqual(4);
        expect(ring.at(-1)).toEqual(ring[0]);
        let twiceArea = 0;
        for (let vertex = 1; vertex < ring.length; vertex++) {
          const [longitude, latitude] = ring[vertex - 1];
          const [nextLongitude, nextLatitude] = ring[vertex];
          twiceArea += longitude * nextLatitude - nextLongitude * latitude;
        }
        return polygonArea + ((index === 0 ? 1 : -1) * Math.abs(twiceArea)) / 2;
      }, 0),
    0
  );
}

async function getDevice() {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Polygon overlay parity requires WebGPU.');
  return device;
}

function prepareInput(
  device: ToolRun['device'],
  sources: MapFeature[],
  masks: MapFeature[],
  values?: ToolValues
): ToolRun {
  const layer = createLayer({name: 'Source', features: sources}, 'source');
  const target = createLayer({name: 'Mask', features: masks}, 'mask');
  return {
    device,
    layer,
    layers: [layer, target],
    rows: sources.map((_, row) => row),
    kind: layer.kind,
    values: values ?? {target: target.id},
    signal: new AbortController().signal
  };
}

async function evaluateCPU(tool: Overlay, input: ToolRun) {
  return overlayTools.find(entry => entry.id === tool)!.run(input);
}

function compareMetadata(cpu: MapDataset, gpu: MapDataset) {
  expect(gpu.name).toBe(cpu.name);
  expect(gpu.summary).toEqual(cpu.summary);
  expect(gpu.style).toEqual(cpu.style);
  expect(gpu.source).toBe(cpu.source + ' · WebGPU (GPUPolygonOverlay)');
  expect(gpu.features.map(feature => feature.properties)).toEqual(
    cpu.features.map(feature => feature.properties)
  );
  expect(gpu.features.map(feature => feature.geometry.type)).toEqual(
    cpu.features.map(feature => feature.geometry.type)
  );
}

it('dissolves shared boundaries by group and treats missing and null keys as one group', async () => {
  const input = prepareInput(
    await getDevice(),
    [
      rectangle(0, 0, 1, 1, {featureCount: 'joined'}),
      rectangle(1, 0, 2, 1, {featureCount: 'joined'}),
      rectangle(3, 0, 4, 1),
      rectangle(5, 0, 6, 1, {featureCount: null})
    ],
    [rectangle(0, 0, 1, 1)],
    {field: 'featureCount'}
  );
  input.rows = [2, 1, 0, 3];
  const cpu = await evaluateCPU('dissolve', input);
  const gpu = await dissolve.run(input);
  compareMetadata(cpu, gpu);
  expect(gpu.features.map(feature => feature.properties)).toEqual([
    {featureCount: 2, group: null},
    {featureCount: 2, group: 'joined'}
  ]);
  expect(gpu.features.map(area)).toEqual([2, 2]);
  expect(cpu.features.map(area)).toEqual([2, 2]);
  expect(gpu.features.map(feature => feature.geometry.type)).toEqual(['MultiPolygon', 'Polygon']);
}, 60000);

it.each([
  {tool: 'clip', areas: [6], properties: [{value: null, 'overlay.value': 'keep'}]},
  {
    tool: 'difference',
    areas: [10, 1],
    properties: [{value: null, 'overlay.value': 'keep'}, {value: 12}]
  },
  {
    tool: 'intersection',
    areas: [4, 4],
    properties: [
      {value: null, 'overlay.value': 'keep', 'overlay.overlay.value': 7},
      {value: null, 'overlay.value': 'keep', 'overlay.overlay.tag': 'second'}
    ]
  }
] as const)('runs $tool on the borrowed device and handles overlapping masks and boundary-only contact', async ({
  tool,
  areas,
  properties
}) => {
  const device = await getDevice();
  const progress = vi.fn();
  const input = {
    ...prepareInput(
      device,
      [
        rectangle(0, 0, 4, 4, {value: null, 'overlay.value': 'keep'}),
        rectangle(4, 1, 5, 2, {value: 12})
      ],
      [rectangle(1, 1, 3, 3, {value: 7}), rectangle(2, 1, 4, 3, {tag: 'second'})]
    ),
    progress
  };
  const cpu = await evaluateCPU(tool, input);
  const submit = vi.spyOn(device, 'submit');
  const destroy = vi.spyOn(device, 'destroy');
  try {
    const gpu = await engines[tool].run(input);
    compareMetadata(cpu, gpu);
    expect(gpu.features.map(area)).toEqual(areas);
    expect(cpu.features.map(area)).toEqual(areas);
    expect(gpu.features.map(feature => feature.properties)).toEqual(properties);
    expect(submit).toHaveBeenCalled();
    expect(destroy).not.toHaveBeenCalled();
    expect(progress).toHaveBeenLastCalledWith(1, 'Finished polygon overlay');
  } finally {
    submit.mockRestore();
    destroy.mockRestore();
  }
}, 60000);

it.each(
  Object.keys(engines) as Overlay[]
)('reports an empty selection for %s like the CPU engine', async tool => {
  const input = prepareInput(await getDevice(), [rectangle(0, 0, 1, 1)], [rectangle(0, 0, 1, 1)]);
  input.rows = [];
  await expect(evaluateCPU(tool, input)).rejects.toThrow('No features remain');
  await expect(engines[tool].run(input)).rejects.toThrow('No features remain');
}, 60000);

it.each(
  Object.keys(engines) as Overlay[]
)('keeps decimal %s areas within 0.000002 square degrees', async tool => {
  const input = prepareInput(
    await getDevice(),
    [rectangle(0, 0, tool === 'dissolve' ? 0.3 : 1, 1)],
    [rectangle(0.3, 0, 1.2, 1)]
  );
  const cpu = await evaluateCPU(tool, input);
  const gpu = await engines[tool].run(input);
  compareMetadata(cpu, gpu);
  expect(cpu.features.map(area)).toEqual([tool === 'clip' || tool === 'intersection' ? 0.7 : 0.3]);
  expect(Math.abs(area(gpu.features[0]) - area(cpu.features[0]))).toBeLessThan(0.000002);
  expect(area(gpu.features[0])).not.toBe(area(cpu.features[0]));
}, 60000);

it.each([
  {tool: 'dissolve', longitude: 0},
  {tool: 'dissolve', longitude: -75},
  {tool: 'clip', longitude: -75},
  {tool: 'difference', longitude: -75},
  {tool: 'intersection', longitude: -75}
] as const)('preserves decimal shared coordinates and contiguity after $tool at $longitude', async ({
  tool,
  longitude
}) => {
  const boundary = longitude + 0.3;
  const sources = [
    rectangle(longitude, 0, boundary, 1, {district: 'west'}),
    rectangle(boundary, 0, longitude + 1, 1, {district: 'east'})
  ];
  const mask =
    tool === 'difference'
      ? rectangle(longitude - 1.1, 2, longitude + 2.2, 3)
      : rectangle(longitude - 1.1, -1, longitude + 2.2, 2);
  const input = prepareInput(
    await getDevice(),
    sources,
    [mask],
    tool === 'dissolve' ? {field: 'district'} : undefined
  );
  const result = await engines[tool].run(input);
  expect(result.features).toHaveLength(2);
  const [west, east] = result.features.map(feature => {
    const {geometry} = feature;
    if (geometry.type !== 'Polygon') throw new Error('Expected one polygon per district.');
    return geometry.coordinates[0].map(([position]) => position);
  });
  expect(Math.max(...west)).toBe(Math.min(...east));
  expect(Math.abs(Math.max(...west) - boundary)).toBeLessThan(0.000002);
  const {vertices, ...offsets} = packMapPolygons(result.features);
  for (const criterion of ['queen', 'rook'] as const) {
    const weights = computeContiguityWeightsOnCPU(
      {...offsets, positions: vertices},
      {criterion, capacity: 2}
    );
    expect(weights.offsets).toEqual(Uint32Array.of(0, 1, 2));
    expect(weights.neighbors).toEqual(Uint32Array.of(1, 0));
  }
}, 60000);

it.each([
  {bounds: [179.3, 30, 180, 31], axis: 0, limit: 180},
  {bounds: [-180, 30, -179.3, 31], axis: 0, limit: -180},
  {bounds: [30, 89.3, 31, 90], axis: 1, limit: 90},
  {bounds: [30, -90, 31, -89.3], axis: 1, limit: -90}
] as const)('publishes a polygon that can reopen at geographic limit $limit', async ({
  bounds,
  axis,
  limit
}) => {
  const [west, south, east, north] = bounds;
  const source = rectangle(west, south, east, north);
  const output = await dissolve.run(prepareInput(await getDevice(), [source], [source], {}));
  const [reopened] = validateMapFeatures(JSON.parse(JSON.stringify(output.features)));
  const {geometry} = reopened;
  expect(geometry).toEqual(output.features[0].geometry);
  if (geometry.type !== 'Polygon') throw new Error('Expected a polygon at the geographic limit.');
  expect(geometry.coordinates[0].map(position => position[axis])).toContain(limit);
}, 60000);

it('checks cancellation between source rows and keeps the borrowed device live', async () => {
  const device = await getDevice();
  const controller = new AbortController();
  const input = prepareInput(
    device,
    [rectangle(0, 0, 1, 1), rectangle(1, 0, 2, 1)],
    [rectangle(0, 0, 2, 1)]
  );
  const progress = vi.fn((_fraction: number, message: string) => {
    if (message.endsWith('(2/2)')) controller.abort(new Error('Stop between overlay passes'));
  });
  await expect(clip.run({...input, signal: controller.signal, progress})).rejects.toThrow(
    'Stop between overlay passes'
  );
  expect(device.isLost).toBe(false);
  expect(progress.mock.calls.some(([fraction]) => fraction === 1)).toBe(false);
}, 60000);

it('closes a narrow dissolve gap on the WebGPU grid', async () => {
  const gap = 2 ** -22;
  const input = prepareInput(
    await getDevice(),
    [rectangle(0, 0, 1, 1), rectangle(1 + gap, 0, 3, 1)],
    [rectangle(0, 0, 3, 1)],
    {}
  );
  const cpu = await evaluateCPU('dissolve', input);
  const gpu = await dissolve.run(input);
  expect(cpu.features[0].geometry.type).toBe('MultiPolygon');
  expect(gpu.features[0].geometry.type).toBe('Polygon');
  // The gap is smaller than one 2^-20 degree lattice cell across this three-degree extent.
  expect(area(gpu.features[0]) - area(cpu.features[0])).toBeCloseTo(gap, 12);
}, 60000);

it.each([
  'clip',
  'difference',
  'intersection'
] as const)('can drop a thin %s sliver on the WebGPU grid', async tool => {
  const sliver = 2 ** -24;
  const input = prepareInput(
    await getDevice(),
    [rectangle(0, 0, 1, 1)],
    [tool === 'difference' ? rectangle(sliver, 0, 2, 1) : rectangle(1 - sliver, 0, 2, 1)]
  );
  const cpu = await evaluateCPU(tool, input);
  expect(cpu.features.map(area)).toEqual([sliver]);
  await expect(engines[tool].run(input)).rejects.toThrow('No features remain');
}, 60000);

it.each(
  Object.keys(engines) as Overlay[]
)('uses even-odd fill for invalid rings in WebGPU %s', async tool => {
  const bowTie: MapFeature = {
    type: 'Feature',
    geometry: {
      type: 'Polygon',
      coordinates: [
        [
          [0, 0],
          [2, 2],
          [0, 2],
          [2, 0],
          [0, 0]
        ]
      ]
    },
    properties: {}
  };
  const input = prepareInput(
    await getDevice(),
    [bowTie],
    [tool === 'difference' ? rectangle(3, 3, 4, 4) : rectangle(0, 0, 2, 2)]
  );
  await expect(evaluateCPU(tool, input)).rejects.toThrow(/invalid/i);
  const gpu = await engines[tool].run(input);
  expect(gpu.features[0].geometry.type).toBe('MultiPolygon');
  expect(gpu.features.map(area)).toEqual([2]);
}, 60000);
