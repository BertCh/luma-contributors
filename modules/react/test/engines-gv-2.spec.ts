// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import type {MapFeature} from '../src/map/features';
import {greatCircleDistance, measureArea} from '../src/map/projection';
import buffer from '../src/workspace/processing/gpu/buffer';
import convexHull from '../src/workspace/processing/gpu/convex-hull';
import simplify from '../src/workspace/processing/gpu/simplify';
import {processingTools, runTool} from '../src/workspace/processing/registry';
import type {ToolRun, ToolValues} from '../src/workspace/processing/types';
import {vectorTools} from '../src/workspace/processing/vector';
import {createLayer} from '../src/workspace/session';

async function requireDevice() {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('The geometry engine tests require WebGPU.');
  return device;
}

function makeRun(device: Device, features: MapFeature[], values: ToolValues): ToolRun {
  const layer = createLayer({name: 'Geometry', features, style: {field: 'value'}}, 'geometry');
  return {
    layer,
    layers: [layer],
    kind: layer.kind,
    rows: features.map((_, index) => index),
    values,
    signal: new AbortController().signal,
    device
  };
}

function point(coordinates: number[], properties: MapFeature['properties'] = {}): MapFeature {
  return {type: 'Feature', geometry: {type: 'Point', coordinates}, properties};
}

async function runCPU(id: string, input: ToolRun) {
  const tool = vectorTools.find(tool => tool.id === id);
  if (!tool) throw new Error('Missing CPU geometry tool ' + id);
  return tool.run(input);
}

function getRings(geometry: MapFeature['geometry']) {
  if (geometry.type === 'Polygon') return geometry.coordinates;
  if (geometry.type === 'MultiPolygon') return geometry.coordinates.flat();
  throw new Error('Expected polygon geometry.');
}

function getArea(geometry: MapFeature['geometry']) {
  const polygons = geometry.type === 'MultiPolygon' ? geometry.coordinates : [getRings(geometry)];
  return polygons.reduce(
    (area, [shell, ...holes]) =>
      area + measureArea(shell) - holes.reduce((sum, hole) => sum + measureArea(hole), 0),
    0
  );
}

function getHullVertices(geometry: MapFeature['geometry']) {
  if (geometry.type === 'Point') return [geometry.coordinates];
  if (geometry.type === 'LineString') return [...geometry.coordinates].sort();
  return getRings(geometry)[0].slice(0, -1).sort();
}

it('buffers individual points and surfaces while retaining null attributes and overlapping source rows', async () => {
  const device = await requireDevice();
  const points = [{...point([12, 45], {value: null}), id: 'point'}];
  const surface: MapFeature = {
    type: 'Feature',
    id: 'line',
    properties: {},
    geometry: {
      type: 'LineString',
      coordinates: [
        [0, 0],
        [0.01, 0]
      ]
    }
  };
  const polygon: MapFeature = {
    type: 'Feature',
    id: 'polygon',
    properties: {value: 3},
    geometry: {
      type: 'Polygon',
      coordinates: [
        [
          [0, 0],
          [0.01, 0],
          [0.01, 0.01],
          [0, 0.01],
          [0, 0]
        ]
      ]
    }
  };
  const one = makeRun(device, points, {meters: 100});
  const pointCPU = await runCPU('buffer', one);
  const pointGPU = await buffer.run(one);
  const [ring] = getRings(pointGPU.features[0].geometry);
  expect(ring).toHaveLength(33);
  expect(ring[0]).toEqual(ring[32]);
  // Each sampled boundary is 100 m from the center to within 2 cm.
  for (const vertex of ring)
    expect(Math.abs(greatCircleDistance([12, 45], vertex) - 100)).toBeLessThan(0.02);
  expect(
    Math.abs(getArea(pointGPU.features[0].geometry) / getArea(pointCPU.features[0].geometry) - 1)
  ).toBeLessThan(0.001);
  expect(pointGPU.source).toContain('WebGPU GPUPointBuffer');
  const rounded = {...one, values: {meters: 100.000003}};
  expect(Math.fround(100.000003)).toBe(100);
  expect((await buffer.run(rounded)).features).toEqual(pointGPU.features);
  expect((await runCPU('buffer', rounded)).features).not.toEqual(pointCPU.features);
  const progress: number[] = [];
  const input = {
    ...makeRun(device, [surface, ...points, polygon], {meters: 100}),
    progress: (fraction: number) => progress.push(fraction)
  };
  const cpu = await runCPU('buffer', input);
  const gpu = await buffer.run(input);
  expect(gpu.name).toEqual(cpu.name);
  expect(gpu.style).toEqual(cpu.style);
  expect(gpu.summary).toEqual(cpu.summary);
  expect(gpu.source).toContain('GPUBufferSurface');
  expect(
    gpu.features.map(feature => [feature.id, feature.properties, feature.geometry.type])
  ).toEqual(cpu.features.map(feature => [feature.id, feature.properties, feature.geometry.type]));
  // Round join and end-cap discretization and the surface snap grid can move the edge slightly.
  for (const index of [0, 2]) {
    const gpuArea = getArea(gpu.features[index].geometry);
    const cpuArea = getArea(cpu.features[index].geometry);
    expect(Math.abs(gpuArea / cpuArea - 1)).toBeLessThan(0.02);
    expect(getRings(gpu.features[index].geometry)).not.toEqual(
      getRings(cpu.features[index].geometry)
    );
  }
  expect(progress.at(-1)).toBe(1);
  expect(device.isLost).toBe(false);
  await expect(buffer.run({...one, rows: []})).rejects.toThrow(/Select at least one/);
  const control = new AbortController();
  await expect(
    buffer.run({...one, signal: control.signal, progress: () => control.abort()})
  ).rejects.toMatchObject({name: 'AbortError'});
  expect(device.isLost).toBe(false);
  const seam = makeRun(device, [point([179.999, 60])], {meters: 1000});
  await expect(runCPU('buffer', seam)).rejects.toThrow(/antimeridian/);
  await expect(buffer.run(seam)).rejects.toThrow(/antimeridian/);
  await expect(buffer.run(makeRun(device, [point([0, 89.999])], {meters: 1000}))).rejects.toThrow(
    /pole/
  );
}, 60000);

it('matches grouped hulls for ordinary coordinates and exposes shared-grid precision on a thin group', async () => {
  const device = await requireDevice();
  const input = makeRun(
    device,
    [
      point([0, 0], {group: 'area'}),
      point([2, 0], {group: 'area'}),
      point([2, 2], {group: 'area'}),
      point([0, 2], {group: 'area'}),
      point([1, 0], {group: 'area'}),
      point([1, 1], {group: 'area'}),
      point([4, 1]),
      point([5, 1], {group: null}),
      point([6, 1], {group: null}),
      point([7, 1], {group: 'point'}),
      point([7, 1], {group: 'point'})
    ],
    {field: 'group'}
  );
  const cpu = await runCPU('convex-hull', input);
  const gpu = await convexHull.run(input);
  expect(gpu.style).toEqual(cpu.style);
  expect(gpu.summary).toEqual(cpu.summary);
  expect(gpu.features.map(feature => feature.geometry.type)).toEqual([
    'Polygon',
    'LineString',
    'Point'
  ]);
  expect(gpu.features.map(feature => feature.properties)).toEqual(
    cpu.features.map(feature => feature.properties)
  );
  expect(gpu.features.map(feature => getHullVertices(feature.geometry))).toEqual(
    cpu.features.map(feature => getHullVertices(feature.geometry))
  );
  expect(getHullVertices(gpu.features[0].geometry)).toEqual([
    [0, 0],
    [0, 2],
    [2, 0],
    [2, 2]
  ]);
  expect(gpu.source).toContain('WebGPU GPUGroupConvexHull');
  await expect(convexHull.run({...input, rows: []})).rejects.toThrow(/No features remain/);
  const thin = makeRun(
    device,
    [
      point([0, 0], {group: 'thin'}),
      point([1, 0], {group: 'thin'}),
      point([0.5, 1e-9], {group: 'thin'}),
      point([120, 10], {group: 'distant'})
    ],
    {field: 'group'}
  );
  expect((await runCPU('convex-hull', thin)).features[0].geometry.type).toBe('Polygon');
  expect((await convexHull.run(thin)).features[0].geometry).toEqual({
    type: 'LineString',
    coordinates: [
      [0, 0],
      [1, 0]
    ]
  });
}, 60000);

it('matches simplification for collinear lines, with explicit float32 and line topology behavior', async () => {
  const device = await requireDevice();
  const line: MapFeature = {
    type: 'Feature',
    id: 1,
    properties: {value: null},
    geometry: {
      type: 'LineString',
      coordinates: [
        [0, 0],
        [1, 0],
        [2, 0]
      ]
    }
  };
  const input = makeRun(device, [line], {tolerance: 0});
  const cpu = await runCPU('simplify', input);
  const gpu = await simplify.run(input);
  expect(gpu.features).toEqual(cpu.features);
  expect(gpu.style).toEqual(cpu.style);
  expect(gpu.summary).toEqual(cpu.summary);
  expect(gpu.features[0].geometry).toEqual({
    type: 'LineString',
    coordinates: [
      [0, 0],
      [2, 0]
    ]
  });
  expect(gpu.source).toContain('WebGPU GPULineSimplification');
  await expect(simplify.run({...input, rows: []})).rejects.toThrow(/No features remain/);
  const boundary = makeRun(
    device,
    [
      {
        ...line,
        geometry: {
          type: 'LineString',
          coordinates: [
            [0, 0],
            [1, Math.fround(0.1)],
            [2, 0]
          ]
        }
      }
    ],
    {tolerance: 0.1}
  );
  expect((await runCPU('simplify', boundary)).features[0]).toEqual(boundary.layer.features[0]);
  expect((await simplify.run(boundary)).features[0].geometry).toEqual({
    type: 'LineString',
    coordinates: [
      [0, 0],
      [2, 0]
    ]
  });
  const boundedLine: MapFeature = {
    ...line,
    bbox: [0, 0, 2, 0.2],
    geometry: {
      type: 'LineString',
      coordinates: [
        [0, 0],
        [1, 0.2],
        [2, 0]
      ]
    }
  };
  const bounded = makeRun(device, [boundedLine], {tolerance: 0.3});
  const boundedResult = (await simplify.run(bounded)).features[0];
  expect(boundedResult).toEqual((await runCPU('simplify', bounded)).features[0]);
  expect(boundedResult.bbox).toBeUndefined();
  const topology = makeRun(
    device,
    [
      {
        ...line,
        geometry: {
          type: 'LineString',
          coordinates: [
            [2, 2],
            [2, 0],
            [6, 5],
            [2, 3],
            [0, 0]
          ]
        }
      }
    ],
    {tolerance: 1.4}
  );
  expect((await runCPU('simplify', topology)).features[0]).toEqual(topology.layer.features[0]);
  expect((await simplify.run(topology)).features[0].geometry).toEqual({
    type: 'LineString',
    coordinates: [
      [2, 2],
      [2, 0],
      [6, 5],
      [0, 0]
    ]
  });
}, 60000);

it('simplifies polygon rings independently and can retain different corners at a large tolerance', async () => {
  const device = await requireDevice();
  const square: MapFeature = {
    type: 'Feature',
    bbox: [0, 0, 1, 1],
    properties: {value: null},
    geometry: {
      type: 'Polygon',
      coordinates: [
        [
          [0, 0],
          [1, 0],
          [1, 1],
          [0, 1],
          [0, 0]
        ]
      ]
    }
  };
  const input = makeRun(device, [square], {tolerance: 0});
  const cpu = await runCPU('simplify', input);
  const gpu = await simplify.run(input);
  expect(gpu.features).toEqual(cpu.features);
  expect(gpu.source).toContain('WebGPU GPUCoverageSimplification');
  const large = {...input, values: {tolerance: 4}};
  const [cpuRing] = getRings((await runCPU('simplify', large)).features[0].geometry);
  const [simplified] = (await simplify.run(large)).features;
  const [gpuRing] = getRings(simplified.geometry);
  expect(simplified.bbox).toBeUndefined();
  expect(cpuRing).toHaveLength(5);
  expect(gpuRing).toHaveLength(4);
  expect(gpuRing[0]).toEqual(gpuRing.at(-1));
}, 120000);

it('refuses a hull that the shared lattice makes noncollinear', async () => {
  const device = await requireDevice();
  const input = makeRun(
    device,
    [
      point([0, 0], {group: 'A'}),
      point([1, 1], {group: 'A'}),
      point([2, 2], {group: 'A'}),
      point([-0.1, 0], {group: 'B'})
    ],
    {field: 'group'}
  );
  expect((await runCPU('convex-hull', input)).features[0].geometry.type).toBe('LineString');
  await expect(convexHull.run(input)).rejects.toThrow(/certify the hull.*Choose CPU/);
}, 60000);

it('checks hole containment before simplifying and preserves a valid disjoint hole', async () => {
  const device = await requireDevice();
  const shell = [
    [0, 0],
    [4, 0],
    [4, 4],
    [0, 4],
    [0, 0]
  ];
  const outside = [
    [5, 5],
    [5, 6],
    [6, 6],
    [6, 5],
    [5, 5]
  ];
  const inside = [
    [1, 1],
    [1, 2],
    [2, 2],
    [2, 1],
    [1, 1]
  ];
  const input = (hole: number[][]) =>
    makeRun(
      device,
      [
        {
          type: 'Feature',
          geometry: {type: 'Polygon', coordinates: [shell, hole]},
          properties: {value: null}
        }
      ],
      {tolerance: 0}
    );
  await expect(runCPU('simplify', input(outside))).rejects.toThrow(/Invalid geometry/);
  await expect(simplify.run(input(outside))).rejects.toThrow(/Invalid geometry/);
  const valid = input(inside);
  const result = await simplify.run(valid);
  expect(result.features).toEqual((await runCPU('simplify', valid)).features);
  expect(result.source).toContain('GPUGeometryValidity');
  const touching = input([
    [0, 2],
    [1, 3],
    [2, 2],
    [1, 1],
    [0, 2]
  ]);
  expect((await runCPU('simplify', touching)).features).toHaveLength(1);
  await expect(simplify.run(touching)).rejects.toThrow(/touching polygon rings.*Choose CPU/);
}, 120000);

it('simplifies a small ring with a repeated start without collapsing it', async () => {
  const device = await requireDevice();
  const ring = [
    [0, 0],
    [0, 0],
    [0, 0],
    [0.0005, 0],
    [0.0005, 0.0005],
    [0, 0.0005],
    [0, 0]
  ];
  const input = makeRun(
    device,
    [
      {
        type: 'Feature',
        geometry: {type: 'Polygon', coordinates: [ring]},
        properties: {}
      }
    ],
    {tolerance: 0.001}
  );
  const cpuArea = getArea((await runCPU('simplify', input)).features[0].geometry);
  const gpuArea = getArea((await simplify.run(input)).features[0].geometry);
  expect(cpuArea).toBeGreaterThan(0);
  expect(gpuArea).toBeGreaterThan(0);
}, 120000);

it('keeps whole-field and reordered mixed-cell precision through Buffer and Filter on both engines', async () => {
  const device = await requireDevice();
  const roundedValue = Math.fround(0.1);
  const features = [0, 0.01, 0.02].map((longitude, row) =>
    point([longitude, 0], {row, 'Whole band': roundedValue, 'Mixed band': roundedValue})
  );
  const layer = createLayer(
    {
      name: 'Mixed buffer input',
      features,
      summary: [
        {
          label: 'grid',
          value: JSON.stringify({
            width: 3,
            height: 1,
            firstCenter: [0, 0],
            spacing: [0.01, 0.01],
            float32Bands: ['Whole band'],
            float32Cells: {'Mixed band': [2]}
          })
        }
      ]
    },
    'mixed-buffer-input'
  );
  const bufferTool = processingTools.find(tool => tool.id === 'buffer');
  const filterTool = processingTools.find(tool => tool.id === 'filter');
  if (!bufferTool || !filterTool) throw new Error('Missing Buffer or Filter.');
  const signal = new AbortController().signal;
  for (const bufferEngine of ['CPU', 'WebGPU'] as const) {
    const buffered = await runTool(bufferTool, {
      layer,
      layers: [layer],
      kind: layer.kind,
      rows: [2, 0],
      values: {meters: 100},
      signal,
      device,
      engine: bufferEngine
    });
    expect(buffered.summary?.some(entry => entry.label === 'grid')).toBe(false);
    expect(buffered.summary?.find(entry => entry.label === 'float32Fields')?.value).toBe(
      '["Whole band"]'
    );
    expect(buffered.summary?.find(entry => entry.label === 'float32Rows')?.value).toBe(
      '{"Mixed band":[0]}'
    );
    const published = createLayer(buffered, 'buffered');
    for (const engine of ['CPU', 'WebGPU'] as const) {
      for (const [field, expected] of [
        ['Whole band', [2, 0]],
        ['Mixed band', [2, 0]]
      ] as const) {
        const result = await runTool(filterTool, {
          layer: published,
          layers: [published],
          kind: published.kind,
          rows: [0, 1],
          values: {field, operator: 'atMost', value: '0.1'},
          signal,
          device,
          engine
        });
        expect(result.features.map(feature => feature.properties['row'])).toEqual(expected);
      }
    }
  }
}, 120000);
