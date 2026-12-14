// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {booleanPointInPolygon} from '@turf/boolean-point-in-polygon';
import type {Polygon} from 'geojson';
import {expect, it, vi} from 'vitest';
import {getFeatureCenter, parseMapFeatures, type MapFeature} from '../src/map/features';
import {EARTH_CIRCUMFERENCE_METERS} from '../src/map/projection';
import {createLayer, getInputKind, loadLayers, saveLayers} from '../src/workspace/session';
import {vectorTools} from '../src/workspace/processing/vector';
import {gpuEngines} from '../src/workspace/processing/gpu';
import {processingTools} from '../src/workspace/processing/tools';
import {getToolDefaults} from '../src/workspace/processing/parameters';
import {getGrid} from '../src/workspace/processing/raster-grid';
import type {ToolRun} from '../src/workspace/processing/types';

const RADIUS = EARTH_CIRCUMFERENCE_METERS / (2 * Math.PI);
const RADIANS = Math.PI / 180;
const ANGULAR_TOLERANCE = 1e-6;
const RELATIVE_TOLERANCE = 2e-5;

function box(west: number, south: number, east: number, north: number) {
  return [
    [west, south],
    [east, south],
    [east, north],
    [west, north],
    [west, south]
  ];
}

function makeInput(
  device: Device,
  geometries: MapFeature['geometry'][],
  rows = geometries.map((_, index) => index)
): ToolRun {
  const layer = createLayer(
    {
      name: 'Geometry fixtures',
      features: geometries.map((geometry, index) => ({
        type: 'Feature',
        id: String(index),
        geometry,
        properties: {value: index ? index : null}
      }))
    },
    'geometry-fixtures'
  );
  return {
    device,
    layer,
    layers: [layer],
    rows,
    kind: getInputKind(layer, rows),
    values: {},
    signal: new AbortController().signal
  };
}

async function requireDevice() {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Geometry engine parity requires WebGPU.');
  return device;
}

function getEngines(toolId: string) {
  const cpu = vectorTools.find(tool => tool.id === toolId);
  const gpu = gpuEngines[toolId];
  if (!cpu || !gpu) throw new Error(`Both engines are required for ${toolId}.`);
  return {cpu, gpu};
}

async function compare(toolId: string, input: ToolRun, contributor: string) {
  const {cpu, gpu} = getEngines(toolId);
  const [cpuResult, gpuResult] = await Promise.all([cpu.run(input), gpu.run(input)]);
  expect(gpuResult.source).toContain(`WebGPU · ${contributor}`);
  expect(gpu.contributors).toContain(contributor);
  expect(gpuResult.name).toBe(cpuResult.name);
  expect(gpuResult.style).toEqual(cpuResult.style);
  if (toolId === 'measure') {
    const precision = gpuResult.summary?.find(item => item.label === 'float32Fields');
    expect(precision).toEqual({
      label: 'float32Fields',
      value: '["lengthMeters","areaSquareMeters"]'
    });
    expect(cpuResult.summary?.find(item => item.label === 'float32Fields')).toBeUndefined();
    expect(gpuResult.summary?.filter(item => item.label !== 'float32Fields') ?? []).toEqual(
      cpuResult.summary ?? []
    );
  } else {
    expect(gpuResult.summary).toEqual(cpuResult.summary);
  }
  expect(gpuResult.features.map(feature => feature.id)).toEqual(
    cpuResult.features.map(feature => feature.id)
  );
  return {cpuResult, gpuResult};
}

function getPoint({geometry}: MapFeature) {
  if (geometry.type !== 'Point') throw new Error('Expected a point result.');
  return geometry.coordinates;
}

function checkRelative(actual: unknown, expected: unknown) {
  expect(typeof actual).toBe('number');
  expect(typeof expected).toBe('number');
  expect(Math.abs(Number(actual) / Number(expected) - 1)).toBeLessThan(RELATIVE_TOLERANCE);
}

it('keeps sparse IDW cells on their source lattice and filters the retained estimate at its float32 boundary', async () => {
  const device = await requireDevice();
  const stations = createLayer(
    {
      name: 'Stations',
      features: parseMapFeatures('lon,lat,rain\n0,0,0.7\n0.01,0.01,0.7\n0.01,0,0.7\n0,0.01,0.7')
    },
    'stations'
  );
  const source: ToolRun = {
    layer: stations,
    layers: [stations],
    kind: stations.kind,
    rows: [0, 1, 2, 3],
    values: {},
    device,
    signal: new AbortController().signal
  };
  const interpolation = processingTools.find(({id}) => id === 'idw-surface')!;
  const {gpu} = getEngines('centers');
  const filter = processingTools.find(({id}) => id === 'filter')!;
  const gridDataset = await interpolation.run({
    ...source,
    engine: 'WebGPU',
    values: getToolDefaults(interpolation, source, {
      field: 'rain',
      resolution: 4,
      radius: 5,
      minimum: 1,
      power: 0
    })
  });
  const surface = createLayer(gridDataset, 'interpolated');
  const rows = [12, 0, 8];
  const input = {...source, layer: surface, layers: [surface], kind: surface.kind, rows};
  const output = await gpu.run(input);
  expect(output.features.map(getPoint)).toEqual(
    rows.map(row => getFeatureCenter(surface.features[row]))
  );
  expect(output.features.map(feature => feature.properties['Estimate'])).toEqual(
    rows.map(() => Math.fround(0.7))
  );
  const restored = loadLayers(saveLayers([createLayer(output, 'centers')]))[0];
  const next = {
    ...input,
    layer: restored,
    layers: [restored],
    kind: restored.kind,
    rows: [0, 1, 2]
  };
  const reconstructed = getGrid(next);
  expect([reconstructed.width, reconstructed.height]).toEqual([4, 4]);
  expect(rows.map(row => reconstructed.rows[row])).toEqual([0, 1, 2]);
  for (const engine of ['CPU', 'WebGPU'] as const) {
    const selected = await filter.run({
      ...next,
      engine,
      values: {field: 'Estimate', operator: 'atLeast', value: '0.7'}
    });
    expect(selected.features.map(feature => feature.id)).toEqual(rows);
  }
});

it('centers preserves mixed row order and uses raw planar bounds at the date line', async () => {
  const device = await requireDevice();
  const progress = vi.fn();
  const input = makeInput(
    device,
    [
      {
        type: 'MultiPoint',
        coordinates: [
          [179, 90],
          [-179, 88]
        ]
      },
      {type: 'Polygon', coordinates: [box(0, 0, 4, 2)]},
      {
        type: 'LineString',
        coordinates: [
          [0, 0],
          [0.123456789, 0.01]
        ]
      }
    ],
    [1, 0, 2]
  );
  const {cpuResult, gpuResult} = await compare(
    'centers',
    {...input, progress},
    'GPUGeometryMeasures'
  );
  expect(gpuResult.features.slice(0, 2)).toEqual(cpuResult.features.slice(0, 2));
  expect(gpuResult.features.slice(0, 2).map(getPoint)).toEqual([
    [2, 1],
    [0, 89]
  ]);
  const [longitude, latitude] = getPoint(gpuResult.features[2]);
  const [expectedLongitude, expectedLatitude] = getPoint(cpuResult.features[2]);
  expect(longitude).toBe(Math.fround(0.123456789) / 2);
  expect(longitude).not.toBe(expectedLongitude);
  expect(Math.abs(longitude - expectedLongitude)).toBeLessThan(ANGULAR_TOLERANCE);
  expect(Math.abs(latitude - expectedLatitude)).toBeLessThan(ANGULAR_TOLERANCE);
  expect(gpuResult.features[1].properties['value']).toBeNull();
  expect(progress).toHaveBeenLastCalledWith(1, 'Centers ready');
  expect(device.isLost).toBe(false);
});

it('centroid uses point counts, planar line lengths, and shell-minus-hole moments', async () => {
  const device = await requireDevice();
  const {cpuResult, gpuResult} = await compare(
    'centroid',
    makeInput(device, [
      {
        type: 'MultiPoint',
        coordinates: [
          [0, 0],
          [0, 0],
          [6, 3]
        ]
      },
      {
        type: 'LineString',
        coordinates: [
          [0, 0],
          [4, 0],
          [4, 2]
        ]
      },
      {type: 'Polygon', coordinates: [box(0, 0, 4, 4), box(1, 1, 2, 2)]}
    ]),
    'GPUGeometryMeasures'
  );
  expect(gpuResult.features[0]).toEqual(cpuResult.features[0]);
  expect(getPoint(gpuResult.features[0])).toEqual([2, 1]);
  for (const [index, expected] of [
    [1, [8 / 3, 1 / 3]],
    [2, [30.5 / 15, 30.5 / 15]]
  ] as const) {
    const actual = getPoint(gpuResult.features[index]);
    const cpu = getPoint(cpuResult.features[index]);
    for (const axis of [0, 1]) {
      expect(Math.abs(actual[axis] - expected[axis])).toBeLessThan(ANGULAR_TOLERANCE);
      expect(Math.abs(actual[axis] - cpu[axis])).toBeLessThan(ANGULAR_TOLERANCE);
    }
  }
  expect(getPoint(gpuResult.features[1])[0]).not.toBe(getPoint(cpuResult.features[1])[0]);
  const {gpu} = getEngines('centroid');
  await expect(
    gpu.run(
      makeInput(device, [
        {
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
        }
      ])
    )
  ).rejects.toThrow(/check validity/i);
});

it('measure preserves nulls, wrapped line lengths, and square-meter area with a hole', async () => {
  const device = await requireDevice();
  const {cpuResult, gpuResult} = await compare(
    'measure',
    makeInput(
      device,
      [
        {type: 'Point', coordinates: [0, 0]},
        {
          type: 'MultiLineString',
          coordinates: [
            [
              [179, 0],
              [-179, 0]
            ],
            [
              [0, 0],
              [1, 0]
            ]
          ]
        },
        {type: 'Polygon', coordinates: [box(0, 0, 4, 4), box(1, 1, 2, 2)]}
      ],
      [2, 0, 1]
    ),
    'GPUGeometryMeasures'
  );
  const [polygon, point, line] = gpuResult.features.map(feature => feature.properties);
  const [cpuPolygon, cpuPoint, cpuLine] = cpuResult.features.map(feature => feature.properties);
  expect(point).toEqual({value: null, lengthMeters: null, areaSquareMeters: null});
  expect(point).toEqual(cpuPoint);
  expect(line['areaSquareMeters']).toBeNull();
  expect(line['areaSquareMeters']).toBe(cpuLine['areaSquareMeters']);
  const area =
    RADIUS ** 2 * RADIANS * (4 * Math.sin(4 * RADIANS) - Math.sin(2 * RADIANS) + Math.sin(RADIANS));
  checkRelative(polygon['areaSquareMeters'], area);
  checkRelative(polygon['areaSquareMeters'], cpuPolygon['areaSquareMeters']);
  checkRelative(polygon['lengthMeters'], cpuPolygon['lengthMeters']);
  checkRelative(line['lengthMeters'], 3 * RADIANS * RADIUS);
  checkRelative(line['lengthMeters'], cpuLine['lengthMeters']);
  expect(gpuResult.features.map(feature => feature.geometry)).toEqual(
    cpuResult.features.map(feature => feature.geometry)
  );
});

it('measure exposes the slanted-edge area model and rejects ambiguous and uncapped polar rings', async () => {
  const device = await requireDevice();
  const {cpuResult, gpuResult} = await compare(
    'measure',
    makeInput(device, [
      {
        type: 'Polygon',
        coordinates: [
          [
            [0, 60],
            [10, 60],
            [10, 80],
            [0, 60]
          ]
        ]
      }
    ]),
    'GPUGeometryMeasures'
  );
  const area = gpuResult.features[0].properties['areaSquareMeters'];
  const cpuArea = cpuResult.features[0].properties['areaSquareMeters'];
  const expectedApproximation =
    (RADIUS ** 2 * (10 * RADIANS) * (Math.sin(80 * RADIANS) - Math.sin(60 * RADIANS))) / 2;
  checkRelative(area, expectedApproximation);
  expect(Math.abs(Number(area) / Number(cpuArea) - 1)).toBeGreaterThan(0.05);
  const {cpu, gpu} = getEngines('measure');
  for (const coordinates of [
    [
      [0, 0],
      [180, 0],
      [60, 30],
      [0, 0]
    ],
    [
      [-135, 80],
      [-45, 80],
      [45, 80],
      [135, 80],
      [-135, 80]
    ]
  ]) {
    const input = makeInput(device, [{type: 'Polygon', coordinates: [coordinates]}]);
    expect((await cpu.run(input)).features[0].properties['areaSquareMeters']).toBeTypeOf('number');
    await expect(gpu.run(input)).rejects.toThrow(/choose CPU.*status/i);
  }
});

it('interior point agrees on a square and searches for more clearance around a hole', async () => {
  const device = await requireDevice();
  const donut: Polygon = {type: 'Polygon', coordinates: [box(0, 0, 10, 10), box(3, 3, 7, 7)]};
  const {cpuResult, gpuResult} = await compare(
    'interior-point',
    makeInput(device, [{type: 'Polygon', coordinates: [box(0, 0, 4, 4)]}, donut]),
    'GPULabelPoint'
  );
  expect(gpuResult.features[0]).toEqual(cpuResult.features[0]);
  expect(getPoint(gpuResult.features[0])).toEqual([2, 2]);
  const cpu = getPoint(cpuResult.features[1]);
  const gpu = getPoint(gpuResult.features[1]);
  expect(booleanPointInPolygon(cpu, donut, {ignoreBoundary: true})).toBe(true);
  expect(booleanPointInPolygon(gpu, donut, {ignoreBoundary: true})).toBe(true);
  expect(gpu).not.toEqual(cpu);
  const clearance = ([longitude, latitude]: number[]) =>
    Math.min(
      longitude,
      latitude,
      10 - longitude,
      10 - latitude,
      Math.hypot(Math.max(3 - longitude, longitude - 7, 0), Math.max(3 - latitude, latitude - 7, 0))
    );
  expect(clearance(cpu)).toBe(1.5);
  expect(clearance(gpu)).toBeGreaterThan(1.7);
  const makeThin = (width: number) =>
    makeInput(device, [
      {type: 'Polygon', coordinates: [box(0, 0, 1, 1)]},
      {type: 'Polygon', coordinates: [box(128, 10, 128 + width, 11)]}
    ]);
  const {gpu: engine} = getEngines('interior-point');
  await expect(engine.run(makeThin(2 ** -16))).rejects.toThrow(/GPULabelPoint at row 2.*status/i);
  await expect(engine.run(makeThin(2 ** -15))).rejects.toThrow(
    /cannot resolve an interior point at row 2/i
  );
  const control = makeThin(2 ** -13);
  const label = getPoint((await engine.run(control)).features[1]);
  const controlPolygon = control.layer.features[1].geometry as Polygon;
  expect(booleanPointInPolygon(label, controlPolygon, {ignoreBoundary: true})).toBe(true);
});

it('measures distant small parts independently and preserves the result in either part order', async () => {
  const device = await requireDevice();
  const side = 2 ** -13;
  const parts = [[box(0, 0, side, side)], [box(1, 1, 1 + side, 1 + side)]];
  const expectedArea = [0, 1].reduce(
    (sum, latitude) =>
      sum +
      RADIUS ** 2 *
        side *
        RADIANS *
        2 *
        Math.cos((latitude + side / 2) * RADIANS) *
        Math.sin((side * RADIANS) / 2),
    0
  );
  const areas: number[] = [];
  const centers: number[][] = [];
  for (const coordinates of [parts, [...parts].reverse()]) {
    const input = makeInput(device, [{type: 'MultiPolygon', coordinates}]);
    const measured = await compare('measure', input, 'GPUGeometryMeasures');
    const measuredArea = measured.gpuResult.features[0].properties['areaSquareMeters'];
    checkRelative(measuredArea, expectedArea);
    checkRelative(measuredArea, measured.cpuResult.features[0].properties['areaSquareMeters']);
    areas.push(Number(measuredArea));
    const centroid = await compare('centroid', input, 'GPUGeometryMeasures');
    const point = getPoint(centroid.gpuResult.features[0]);
    const reference = getPoint(centroid.cpuResult.features[0]);
    for (const axis of [0, 1]) {
      expect(Math.abs(point[axis] - (1 + side) / 2)).toBeLessThan(ANGULAR_TOLERANCE);
      expect(Math.abs(point[axis] - reference[axis])).toBeLessThan(ANGULAR_TOLERANCE);
    }
    centers.push(point);
  }
  checkRelative(areas[0], areas[1]);
  expect(Math.abs(centers[0][0] - centers[1][0])).toBeLessThan(ANGULAR_TOLERANCE);
  expect(Math.abs(centers[0][1] - centers[1][1])).toBeLessThan(ANGULAR_TOLERANCE);
});

it('rejects outside holes, asymmetric self-intersections and collapsed line parts', async () => {
  const device = await requireDevice();
  const outsideHole: Polygon = {type: 'Polygon', coordinates: [box(0, 0, 1, 1), box(2, 2, 6, 6)]};
  const asymmetricBowtie: Polygon = {
    type: 'Polygon',
    coordinates: [
      [
        [0, 0],
        [4, 4],
        [0, 3],
        [2, 0],
        [0, 0]
      ]
    ]
  };
  for (const toolId of ['centroid', 'interior-point']) {
    const {cpu, gpu} = getEngines(toolId);
    for (const polygon of [outsideHole, asymmetricBowtie]) {
      const input = makeInput(device, [polygon]);
      await expect(cpu.run(input)).rejects.toThrow(/invalid geometry/i);
      await expect(gpu.run(input)).rejects.toThrow(/invalid geometry at row 1/i);
    }
  }
  const {cpu, gpu} = getEngines('centroid');
  const input = makeInput(device, [
    {
      type: 'MultiLineString',
      coordinates: [
        [
          [0, 0],
          [4, 0]
        ],
        [
          [1, 1],
          [1, 1]
        ]
      ]
    }
  ]);
  await expect(cpu.run(input)).rejects.toThrow(/invalid geometry/i);
  await expect(gpu.run(input)).rejects.toThrow(/invalid geometry at row 1/i);
});

it('retains singleton coordinates, restores both geographic boundaries, and reloads the result', async () => {
  const device = await requireDevice();
  const input = makeInput(device, [
    {type: 'Point', coordinates: [-122.1, 37.2]},
    {type: 'Point', coordinates: [180, 90]},
    {type: 'Point', coordinates: [-180, -90]},
    {
      type: 'LineString',
      coordinates: [
        [-122.1, 37.2],
        [-122, 37.2]
      ]
    },
    {
      type: 'LineString',
      coordinates: [
        [180, 88],
        [180, 90]
      ]
    },
    {
      type: 'LineString',
      coordinates: [
        [-180, -90],
        [-180, -88]
      ]
    },
    {
      type: 'LineString',
      coordinates: [
        [0, 90],
        [2, 90]
      ]
    },
    {
      type: 'LineString',
      coordinates: [
        [0, -90],
        [2, -90]
      ]
    }
  ]);
  for (const toolId of ['centers', 'centroid']) {
    const {gpu} = getEngines(toolId);
    const dataset = await gpu.run(input);
    const saved = saveLayers([createLayer(dataset, toolId)]);
    const features = loadLayers(saved)[0].features;
    expect(features.map(getPoint).slice(0, 3)).toEqual([
      [-122.1, 37.2],
      [180, 90],
      [-180, -90]
    ]);
    expect(getPoint(features[4])[0]).toBeCloseTo(180, 4);
    expect(getPoint(features[5])[0]).toBeCloseTo(-180, 4);
    expect(getPoint(features[6])[1]).toBeCloseTo(90, 4);
    expect(getPoint(features[7])[1]).toBeCloseTo(-90, 4);
  }
});

it('routes unstable slanted shells with holes to CPU and refuses zero-area float32 measurements', async () => {
  const device = await requireDevice();
  const hole = [
    [0.1, 60.01],
    [5, 69.98],
    [9.99, 79.96],
    [9.99, 60.01],
    [0.1, 60.01]
  ];
  const shells = [
    [
      [0, 60],
      [10, 60],
      [10, 80],
      [0, 60]
    ],
    [
      [0, 60],
      [10, 60],
      [10, 80],
      [5, 70],
      [0, 60]
    ]
  ];
  const {cpu, gpu} = getEngines('measure');
  const registered = processingTools.find(({id}) => id === 'measure');
  if (!registered) throw new Error('Measure must be registered.');
  for (const shell of shells) {
    const input = makeInput(device, [{type: 'Polygon', coordinates: [shell, hole]}]);
    expect(gpu.supports?.(input)).toBe(false);
    await expect(gpu.run(input)).rejects.toThrow(/choose CPU.*holes and slanted edges/i);
    const result = await registered.run(input);
    expect(result.summary?.[0]).toEqual({label: 'Engine', value: 'CPU'});
    checkRelative(result.features[0].properties['areaSquareMeters'], 4_648_189_809);
  }
  const thin = makeInput(device, [
    {
      type: 'Polygon',
      coordinates: [
        [
          [-130, 40],
          [-129.999994, 40.0001],
          [-130, 40.0002],
          [-130, 40]
        ]
      ]
    }
  ]);
  checkRelative((await cpu.run(thin)).features[0].properties['areaSquareMeters'], 5.683);
  await expect(gpu.run(thin)).rejects.toThrow(/row 1.*choose CPU/i);
});

it('rejects an empty selection for each engine and cancels before submitting', async () => {
  const device = await requireDevice();
  const geometry: Polygon = {type: 'Polygon', coordinates: [box(0, 0, 1, 1)]};
  for (const id of ['measure', 'centers', 'centroid', 'interior-point']) {
    const {cpu, gpu} = getEngines(id);
    const input = makeInput(device, [geometry], []);
    await expect(cpu.run(input)).rejects.toThrow(/select|no features/i);
    await expect(gpu.run(input)).rejects.toThrow(/select at least one/i);
    const controller = new AbortController();
    await expect(
      gpu.run({
        ...input,
        rows: [0],
        signal: controller.signal,
        progress(fraction) {
          if (fraction > 0) controller.abort(new Error('cancel before submission'));
        }
      })
    ).rejects.toThrow('cancel before submission');
  }
  expect(device.isLost).toBe(false);
});
