// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import {expect, it, vi} from 'vitest';
import type {MapFeature} from '../src/map/features';
import {executeTool} from '../src/workspace/processing/execution';
import catchment from '../src/workspace/processing/gpu/catchment';
import countWithinDistance, {
  getDistanceCountPlan
} from '../src/workspace/processing/gpu/count-within-distance';
import {
  checkSpatialBuffer,
  getSpatialRowIssue,
  getSpatialPairLimit
} from '../src/workspace/processing/gpu/gv-5-graph';
import {
  assembleCatchment,
  assembleNearest,
  getRadiusLimit,
  packFeatureCenters,
  prepareProximity,
  proximityResult
} from '../src/workspace/processing/gpu/gv-5-proximity';
import {createFieldThreshold} from '../src/workspace/processing/gpu/gv-7-precision';
import joinAreas from '../src/workspace/processing/gpu/join-areas';
import join from '../src/workspace/processing/gpu/join';
import nearest from '../src/workspace/processing/gpu/nearest';
import {getPolygonMembership} from '../src/workspace/processing/gpu/polygon-membership';
import {checkPolygonGeometry, polygonTool} from '../src/workspace/processing/gpu/polygon-tools';
import {packPolygonRings} from '../src/workspace/processing/gpu/pack';
import {gridPolygon} from '../src/workspace/processing/raster-grid';
import type {ToolImplementation, ToolRun, ToolValues} from '../src/workspace/processing/types';
import {vectorTools} from '../src/workspace/processing/vector';
import {createLayer, type MapLayer} from '../src/workspace/session';

const line: MapFeature = {
  type: 'Feature',
  geometry: {
    type: 'LineString',
    coordinates: [
      [119.5, 10],
      [121, 20]
    ]
  },
  properties: {name: 'Street', value: 1}
};
const pole: MapFeature = {
  type: 'Feature',
  geometry: {type: 'Point', coordinates: [12, 90]},
  properties: {name: 'Pole', value: null}
};
const seam: MapFeature = {
  type: 'Feature',
  geometry: {type: 'Point', coordinates: [180, 0]},
  properties: {name: 'Seam', value: 0.1}
};

const layer = createLayer({name: 'Test features', features: [line, pole, seam]}, 'test');
const run: ToolRun = {
  layer,
  kind: layer.kind,
  layers: [layer],
  rows: [2, 0],
  values: {target: layer.id, meters: 0.1, field: 'value'},
  signal: new AbortController().signal
};

const square: MapFeature = {
  type: 'Feature',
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
  },
  properties: {}
};

function getBorrowedDevice() {
  const createBuffer = vi.fn(() => {
    throw new Error('Unexpected GPU buffer allocation');
  });
  const device = {type: 'webgpu', isLost: false, createBuffer} as unknown as Device;
  return {device, createBuffer};
}

function createRun(
  source: MapLayer,
  target: MapLayer,
  device: Device,
  values: ToolValues = {},
  rows = source.features.map((_, index) => index)
): ToolRun {
  return {
    layer: source,
    kind: source.kind,
    layers: source === target ? [source] : [source, target],
    rows,
    values: {target: target.id, ...values},
    signal: new AbortController().signal,
    device
  };
}

function createTool(id: string, implementation: ToolImplementation) {
  const tool = vectorTools.find(candidate => candidate.id === id);
  if (!tool) throw new Error(`Missing CPU tool ${id}`);
  return {...tool, engine: 'WebGPU' as const, engines: {CPU: tool, WebGPU: implementation}};
}

it('packs bounding-box centers in the requested order and canonicalizes physically equal pole and seam centers', () => {
  expect(Array.from(packFeatureCenters(layer.features, [2, 0, 1]))).toEqual([
    -180, 0, 120.25, 15, 0, 90
  ]);
  expect(prepareProximity(run, 'catchment')).toMatchObject({
    sameLayer: true,
    targetCount: 2,
    field: 'value'
  });
  expect(() => prepareProximity({...run, rows: [2, 2]}, 'nearest')).toThrow(/unique source rows/);
  expect(() => prepareProximity({...run, rows: [2]}, 'nearest')).toThrow(/No other target/);
});

it('packs decimal radius limits as float32 and rejects an unrepresentable positive radius', () => {
  expect(getRadiusLimit(0.1)).toBe(Math.fround(0.1));
  expect(getRadiusLimit(0.1)).toBeGreaterThan(0.1);
  expect(() => getRadiusLimit(1e-50)).toThrow(/float32 limit.*Choose CPU/);
  expect(() => getRadiusLimit(0)).toThrow(/positive catchment radius/);
});

it('bounds uploads, rows, pair slots and polygon vertices before allocating GPU resources', () => {
  const deviceLimits = {maxBufferSize: 128 * 1024 ** 2, maxStorageBufferBindingSize: 32_000};
  expect(getSpatialPairLimit(deviceLimits, 0)).toBe(1000);
  expect(() => checkSpatialBuffer(deviceLimits, 32_004, 'Polygon vertices')).toThrow(
    /buffer limit/
  );
  expect(() => getSpatialPairLimit(deviceLimits, 256 * 1024 ** 2)).toThrow(/byte budget/);
  expect(getSpatialRowIssue('Join', 100_001, 1)).toMatch(/100,000 rows/);
  const polygon: MapFeature = {
    type: 'Feature',
    geometry: {type: 'Polygon', coordinates: [new Array<number[]>(1_000_000)]},
    properties: {}
  };
  expect(() => checkPolygonGeometry([polygon])).toThrow(/one million vertices, rings and parts/);
  const crossing: MapFeature = {
    type: 'Feature',
    geometry: {
      type: 'Polygon',
      coordinates: [
        [
          [179, 0],
          [-179, 0],
          [-179, 1],
          [179, 0]
        ]
      ]
    },
    properties: {}
  };
  expect(() => checkPolygonGeometry([crossing])).toThrow(/Area 1 crosses the antimeridian/);
});

it('stops oversized expanded polygon workloads before allocating any GPU buffers', async () => {
  const {device, createBuffer} = getBorrowedDevice();
  const origin = createLayer({name: 'Square', features: [square]}, 'square');
  const data = packPolygonRings(createRun(origin, origin, device));
  await expect(
    getPolygonMembership({
      device,
      signal: new AbortController().signal,
      positions: new Float32Array(65_536 * 2),
      data: {...data, count: 10_000},
      byPoint: false
    })
  ).rejects.toThrow(/25 million possible point–polygon pairs/);
  expect(createBuffer).not.toHaveBeenCalled();
});

it('dispatches sparse catchments to CPU when the WebGPU possible-pair budget is exceeded', async () => {
  const {device, createBuffer} = getBorrowedDevice();
  const observations = createLayer(
    {
      name: 'Sparse points',
      features: Array.from({length: 5001}, (_, index) => ({
        ...pole,
        geometry: {type: 'Point', coordinates: [index / 100, 0]}
      }))
    },
    'sparse'
  );
  const tool = createTool('catchment', catchment);
  const settings = createRun(observations, observations, device, {meters: 100});
  const result = await executeTool(tool, settings);
  expect(result.summary).toContainEqual({label: 'Engine', value: 'CPU'});
  expect(result.features).toHaveLength(5001);
  expect(result.features.every(feature => feature.properties['nearbyCount'] === 0)).toBe(true);
  await expect(executeTool(tool, {...settings, engine: 'WebGPU'})).rejects.toThrow(
    /25 million possible center pairs.*choose CPU/i
  );
  expect(createBuffer).not.toHaveBeenCalled();
});

it('admits distance counting by expanded selected and target locations before dispatch', async () => {
  const {device, createBuffer} = getBorrowedDevice();
  const sites = createLayer(
    {
      name: 'Sparse multipart origins',
      features: Array.from({length: 2501}, (_, row) => ({
        ...pole,
        geometry: {
          type: 'MultiPoint',
          coordinates: [
            [row / 100, 0],
            [row / 100, 0.0001]
          ]
        }
      }))
    },
    'multipart-radius-origins'
  );
  const run = createRun(sites, sites, device, {meters: 100});
  expect(getDistanceCountPlan(run)).toMatchObject({
    queryCount: 5002,
    targetCount: 5002,
    multipart: true
  });
  const filtered = {...run, rows: run.rows.slice(1)};
  expect(countWithinDistance.supports?.(filtered)).toBe(true);
  expect(getDistanceCountPlan(filtered)).toMatchObject({queryCount: 5000, targetCount: 5000});
  const differentTarget = createLayer(
    {name: 'Targets', features: sites.features},
    'multipart-radius-targets'
  );
  expect(
    getDistanceCountPlan(createRun(sites, differentTarget, device, {meters: 100}, [1]))
  ).toMatchObject({queryCount: 2, targetCount: 5002});
  const tool = createTool('count-within-distance', countWithinDistance);
  const result = await executeTool(tool, run);
  expect(result.summary).toContainEqual({label: 'Engine', value: 'CPU'});
  expect(result.features).toHaveLength(2501);
  expect(result.features.every(feature => feature.properties['count'] === 2)).toBe(true);
  await expect(executeTool(tool, {...run, engine: 'WebGPU'})).rejects.toThrow(
    /25 million possible location pairs.*choose CPU/i
  );
  expect(createBuffer).not.toHaveBeenCalled();
});

it('rejects a single multipart origin whose possible matches exceed one batch', () => {
  const {device} = getBorrowedDevice();
  const origins = createLayer(
    {
      name: 'Large origin',
      features: [
        {
          ...pole,
          geometry: {
            type: 'MultiPoint',
            coordinates: Array.from({length: 1001}, () => [0, 0])
          }
        }
      ]
    },
    'large-origin'
  );
  const targets = createLayer(
    {name: 'Targets', features: Array.from({length: 1000}, () => pole)},
    'target-positions'
  );
  const run = createRun(origins, targets, device, {meters: 100});
  expect(countWithinDistance.supports?.(run)).toBe(false);
  const explicit: ToolRun = {...run, engine: 'WebGPU'};
  expect(() => countWithinDistance.supports?.(explicit)).toThrow(
    /One multipart origin exceeds one million possible target matches.*choose CPU/i
  );
});

it('keeps mixed-cell thresholds on retained geometry and clears old join-summary precision', async () => {
  const {device, createBuffer} = getBorrowedDevice();
  const below = Math.fround(0.7);
  const grid = {
    width: 2,
    height: 1,
    spacing: [1, 1],
    firstCenter: [0.5, 0.5],
    float32Cells: {Filled: [1], mean: [0]}
  };
  const zones = createLayer(
    {
      name: 'Measured grid',
      features: [1, 0].map(cell => ({
        ...square,
        geometry: gridPolygon([0, 0, 2, 1], 2, 1, cell),
        properties: {Filled: below, mean: below},
        lumaPointJoinFields: new Set(['mean'])
      })),
      summary: [{label: 'grid', value: JSON.stringify(grid)}]
    },
    'measured-grid'
  );
  const verifyThreshold = (result: Parameters<typeof createLayer>[0], generatedField?: string) => {
    const published = createLayer(result, 'published-grid');
    const threshold = createFieldThreshold(published, 'Filled', 0.7);
    expect(
      published.columns
        .find(column => column.key === 'Filled')
        ?.values.map((value, row) => value >= threshold(row))
    ).toEqual([true, true]);
    if (generatedField)
      expect(published.summary).toContainEqual({
        label: 'float32Fields',
        value: JSON.stringify([generatedField])
      });
  };
  const settings = createRun(zones, layer, device);
  verifyThreshold(
    proximityResult(
      settings,
      'nearest',
      prepareProximity(settings, 'nearest'),
      [assembleNearest(layer, 0, 0.125), assembleNearest(layer, 0, 0.125)],
      ['GPUNearestFeatureJoin']
    ),
    'nearestMeters'
  );
  verifyThreshold(
    proximityResult(
      {...settings, values: {...settings.values, field: 'value'}},
      'catchment',
      prepareProximity({...settings, values: {...settings.values, field: 'value'}}, 'catchment'),
      [assembleCatchment({count: 1}), assembleCatchment({count: 0})],
      ['GPUNeighborSearch']
    )
  );

  const points = createLayer({name: 'Observations', features: [pole]}, 'query-points');
  const joined = await joinAreas.run(createRun(points, zones, device, {}, []));
  verifyThreshold(joined);
  expect(joined.summary).toEqual([
    {
      label: 'grid',
      value: JSON.stringify({...grid, float32Cells: {Filled: [1]}})
    }
  ]);
  expect(createBuffer).not.toHaveBeenCalled();
});

it('dispatches polygon joins to CPU when multipart point locations exceed the WebGPU work limit', async () => {
  const {device, createBuffer} = getBorrowedDevice();
  const observations = createLayer(
    {
      name: 'Multipart observations',
      features: [
        {
          ...pole,
          geometry: {type: 'MultiPoint', coordinates: Array.from({length: 6000}, () => [2, 2])}
        }
      ]
    },
    'multipart'
  );
  const zones = createLayer(
    {name: 'Zones', features: Array.from({length: 5000}, () => square)},
    'zones'
  );
  const settings = createRun(observations, zones, device);
  const tool = createTool('join-areas', joinAreas);
  const result = await executeTool(tool, settings);
  expect(result.summary).toContainEqual({label: 'Engine', value: 'CPU'});
  expect(result.features).toHaveLength(5000);
  expect(result.features.every(feature => feature.properties['count'] === 0)).toBe(true);
  await expect(executeTool(tool, {...settings, engine: 'WebGPU'})).rejects.toThrow(
    /25 million possible point–polygon pairs.*choose CPU/i
  );
  expect(createBuffer).not.toHaveBeenCalled();
});

it('dispatches oversized nearest targets to CPU and preserves the explicit row-limit error', async () => {
  const {device, createBuffer} = getBorrowedDevice();
  const sources = createLayer({name: 'Origin', features: [pole]}, 'origin');
  const targets = createLayer(
    {name: 'Targets', features: Array.from({length: 100_001}, () => pole)},
    'targets'
  );
  const settings = createRun(sources, targets, device);
  const tool = createTool('nearest', nearest);
  const result = await executeTool(tool, settings);
  expect(result.summary).toContainEqual({label: 'Engine', value: 'CPU'});
  expect(result.features[0].properties).toMatchObject({nearestIndex: 0, nearestMeters: 0});
  await expect(executeTool(tool, {...settings, engine: 'WebGPU'})).rejects.toThrow(
    /100,000 rows.*choose CPU/i
  );
  expect(createBuffer).not.toHaveBeenCalled();
});

it('rejects whitespace-only numeric fields and preserves exact padded keys in both join directions', async () => {
  const {device, createBuffer} = getBorrowedDevice();
  const points = createLayer(
    {
      name: 'Padded fields',
      features: [{...pole, properties: {' ': 1, ' value ': 2}}]
    },
    'padded'
  );
  const areas = createLayer({name: 'Square', features: [square]}, 'square');
  const cases = [
    {source: areas, target: points, implementation: join},
    {source: points, target: areas, implementation: joinAreas}
  ];
  for (const {source, target, implementation} of cases) {
    const settings = createRun(source, target, device, {field: ' '}, []);
    await expect(implementation.run(settings)).rejects.toThrow('Choose a numeric point field.');
    const result = await implementation.run({
      ...settings,
      values: {...settings.values, field: ' value '}
    });
    expect(result.name).toBe('Point statistics ·  value ');
  }
  expect(createBuffer).not.toHaveBeenCalled();
});

it('preserves rejection of nested holes in the shared selection engine', async () => {
  const {device, createBuffer} = getBorrowedDevice();
  const nested: MapFeature = {
    ...square,
    geometry: {
      type: 'Polygon',
      coordinates: [
        [
          [0, 0],
          [4, 0],
          [4, 4],
          [0, 4],
          [0, 0]
        ],
        [
          [1, 1],
          [3, 1],
          [3, 3],
          [1, 3],
          [1, 1]
        ],
        [
          [1.5, 1.5],
          [2.5, 1.5],
          [2.5, 2.5],
          [1.5, 2.5],
          [1.5, 1.5]
        ]
      ]
    }
  };
  const areas = createLayer({name: 'Nested holes', features: [nested]}, 'nested');
  const points = createLayer(
    {name: 'Points', features: [{...pole, geometry: {type: 'Point', coordinates: [0.5, 0.5]}}]},
    'points'
  );
  await expect(polygonTool('selection').run(createRun(points, areas, device))).rejects.toThrow(
    'Invalid geometry'
  );
  expect(createBuffer).not.toHaveBeenCalled();
});

it('preserves user-owned count and numeric join conflict checks before packing', async () => {
  const {device, createBuffer} = getBorrowedDevice();
  const points = createLayer({name: 'Observations', features: [pole]}, 'points');
  for (const field of ['count', 'mean']) {
    const areas = createLayer(
      {name: 'User attributes', features: [{...square, properties: {[field]: 7}}]},
      field
    );
    await expect(join.run(createRun(areas, points, device))).rejects.toThrow(field);
    await expect(joinAreas.run(createRun(points, areas, device))).rejects.toThrow(field);
  }
  expect(createBuffer).not.toHaveBeenCalled();
});

it('checks the remaining batch row and cell budgets before allocating spatial results', async () => {
  const {device, createBuffer} = getBorrowedDevice();
  const points = createLayer({name: 'Observations', features: [pole, seam]}, 'points');
  const zones = createLayer({name: 'Areas', features: [square, square]}, 'areas');
  const joinInput = createRun(points, zones, device, {}, [0]);
  await expect(joinAreas.run({...joinInput, outputLimits: {rows: 1}})).rejects.toThrow(
    /1-row output budget/
  );
  const proximityInput = createRun(points, points, device, {meters: 100});
  await expect(catchment.run({...proximityInput, outputLimits: {rows: 1}})).rejects.toThrow(
    /1-row output budget/
  );
  await expect(nearest.run({...proximityInput, outputLimits: {cells: 8}})).rejects.toThrow(
    /8-cell output budget/
  );

  const previous = {
    ...square,
    properties: {count: 2, validCount: 1, sum: 2, mean: 2, min: 2, max: 2},
    lumaPointJoinFields: new Set(['count', 'validCount', 'sum', 'mean', 'min', 'max'])
  };
  const refreshed = createLayer({name: 'Previous join', features: [previous]}, 'refresh');
  const emptyJoin = createRun(points, refreshed, device, {}, []);
  const result = await joinAreas.run({...emptyJoin, outputLimits: {rows: 1, cells: 3}});
  expect(result.features[0].properties).toEqual({count: 0});
  expect(createBuffer).not.toHaveBeenCalled();
});

it('keeps a different same-named nearest layer bound by its stable ID', () => {
  const {device} = getBorrowedDevice();
  const source = createLayer({name: 'Sites', features: [pole]}, 'source-sites');
  const target = createLayer({name: 'Sites', features: [seam]}, 'target-sites');
  const settings = createRun(source, target, device);
  expect(prepareProximity(settings, 'nearest')).toMatchObject({
    target,
    sameLayer: false,
    targetCount: 1
  });
});

it('assembles original nearest row IDs and nullable numeric summaries on the selected features', () => {
  const selected = prepareProximity(run, 'nearest');
  const neighbor = assembleNearest(layer, 0, 12.5);
  expect(neighbor).toEqual({nearestIndex: 0, nearestLabel: 'Street', nearestMeters: 12.5});
  expect(() => assembleNearest(layer, 0xffffffff, -1)).toThrow(/No matching target/);
  const published = proximityResult(
    run,
    'nearest',
    selected,
    [neighbor, assembleNearest(layer, 2, 12.5)],
    ['GPUNearestFeatureJoin']
  );
  expect(published.features.map(({geometry}) => geometry)).toEqual([seam.geometry, line.geometry]);
  expect(published.source).toContain('WebGPU (GPUNearestFeatureJoin)');
  expect(assembleCatchment({count: 1})).toEqual({nearbyCount: 1});
  expect(
    assembleCatchment({count: 1, validCount: 0, sum: null, mean: null, min: null, max: null})
  ).toEqual({
    nearbyCount: 1,
    nearbyValid: 0,
    nearbySum: null,
    nearbyMean: null,
    nearbyMin: null,
    nearbyMax: null
  });
});

it('requires a borrowed WebGPU device and honors cancellation before input packing', async () => {
  const controller = new AbortController();
  controller.abort(new Error('Canceled GV-5 run'));
  for (const implementation of [join, joinAreas, nearest, catchment]) {
    await expect(implementation.run(run)).rejects.toThrow(/requires a live WebGPU device/);
    await expect(implementation.run({...run, signal: controller.signal})).rejects.toThrow(
      'Canceled GV-5 run'
    );
  }
});
