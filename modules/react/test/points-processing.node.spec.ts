// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import {getFeatureBounds, parseMapFeatures} from '../src/map/features';
import {createLayer, type MapLayer} from '../src/workspace/session';
import {pointTools} from '../src/workspace/processing/points';
import {getToolDefaults, getToolIssue} from '../src/workspace/processing/parameters';
import {
  cellIndex,
  collectObservations,
  createTimeBoundaries,
  findTimePeriod,
  gridResult,
  type PointGrid
} from '../src/workspace/processing/points-grid';
import {analyzeLattice, getScoreTrend} from '../src/workspace/processing/points-hotspots';
import {
  checkPredictions,
  fitPointVariogram
} from '../src/workspace/processing/points-interpolation';
import type {ToolValues} from '../src/workspace/processing/types';

function points(text: string, name = 'Sites') {
  return createLayer({name, features: parseMapFeatures('lon,lat,reading,time\n' + text)}, name);
}
const layer = points('0,1,10,0\n1,0,20,1\n0,1,30,4\n0.5,0.5,40,5\n0.1,0.7,,6');

function input(dataset: MapLayer, overrides: ToolValues = {}, other?: MapLayer) {
  return {
    layer: dataset,
    layers: other ? [dataset, other] : [dataset],
    rows: dataset.features.map((_, row) => row),
    kind: dataset.kind,
    signal: new AbortController().signal,
    values: overrides
  };
}

function execute(id: string, run = input(layer)) {
  const tool = pointTools.find(item => item.id === id)!;
  const values = {...getToolDefaults(tool, run), ...run.values};
  expect(getToolIssue(tool, run, values)).toBeUndefined();
  return tool.run({...run, values});
}

test('period bins include outer edges and preserve empty, appeared and disappeared cells', async () => {
  const result = await execute(
    'period-comparison',
    input(layer, {resolution: 4, statistic: 'sum', field: 'reading'})
  );
  expect(result.features).toHaveLength(16);
  expect(result.features[0].properties).toMatchObject({
    Before: 10,
    After: 30,
    Difference: 20,
    'Change (%)': 200
  });
  expect(result.features[10].properties).toMatchObject({
    Before: 0,
    After: 40,
    Coverage: 'Appeared',
    'Change (%)': null
  });
  expect(result.features[15].properties).toMatchObject({
    Before: 20,
    After: 0,
    Difference: -20,
    Coverage: 'Disappeared'
  });
  expect(result.features[2].properties).toMatchObject({Before: 0, After: 0, Coverage: 'Empty'});
  const later = points('0,1,33,1\n0,1,35,2', 'Later');
  const comparison = await execute(
    'period-comparison',
    input(
      layer,
      {
        resolution: 4,
        source: 'layers',
        target: 'Later',
        statistic: 'mean',
        field: 'reading',
        other: 'reading'
      },
      later
    )
  );
  expect(comparison.features[0].properties).toMatchObject({Before: 20, After: 34, Difference: 14});
  expect(comparison.features[15].properties).toMatchObject({
    Before: 20,
    After: null,
    Difference: null
  });
});

test('Gaussian density uses weights and geographic distances at cell centers', async () => {
  const sites = points('0,1,0,0\n1,0,0,1\n0.125,0.875,2,1');
  const result = await execute(
    'density-surface',
    input(sites, {resolution: 4, bandwidth: 1, weight: 'reading'})
  );
  expect(result.features[0].properties['Weight per km²']).toBeCloseTo(1 / Math.PI, 12);
  expect(result.features[15].properties['Weight per km²']).toBe(0);
});

test('DBSCAN separates noise, core and border while omitting the noise point from the hull', async () => {
  const selected = points('0,0,1,0\n0.005,0,2,0\n0,0.005,3,0\n0.012,0,4,0\n1,1,5,0');
  const run = input(selected, {minimum: 3, radius: 1});
  const result = await execute('dbscan', run);
  expect(result.features.map(feature => feature.properties['Membership'])).toEqual([
    'Core',
    'Core',
    'Core',
    'Border',
    'Noise'
  ]);
  expect(result.table).toHaveLength(1);
  const footprint = await execute('cluster-footprints', run);
  expect(footprint.features).toHaveLength(1);
  expect(footprint.features[0].properties['Members']).toBe(4);
  expect(footprint.features[0].properties['Area (km²)']).toBeCloseTo(0.371, 3);
  expect(selected.features[0].properties).not.toHaveProperty('Membership');
  const seam = points('-179.999,0,1,0\n179.999,0,2,0');
  const wrapped = await execute('dbscan', input(seam, {minimum: 2, radius: 1}));
  expect(wrapped.features.map(feature => feature.properties['Cluster'])).toEqual([1, 1]);
  await expect(execute('cluster-footprints', input(seam, {minimum: 2, radius: 1}))).rejects.toThrow(
    'regional cluster'
  );
});

test('point Gi* includes empty cells and adjusts for the full testable lattice', async () => {
  const grid = {
    width: 4,
    height: 4,
    bounds: [0, 0, 1, 1] as [number, number, number, number],
    size: 16
  };
  const counts = new Float64Array(16);
  counts[0] = 1;
  const analysis = analyzeLattice(grid, counts);
  expect(analysis.neighbors[0]).toBe(3);
  expect(analyzeLattice(grid, counts, false).neighbors[0]).toBe(2);
  expect(analysis.scores[0]).toBeCloseTo(Math.sqrt(3), 9);
  expect(analysis.probabilities[0]).toBeCloseTo(0.0832645, 6);
  expect(analysis.adjusted[0]).toBeGreaterThan(analysis.probabilities[0]);
  const result = await execute('hot-spot-map', input(layer, {resolution: 4}));
  expect(result.features).toHaveLength(16);
  expect(result.features[3].properties['Count']).toBe(0);
  expect(result.features[3].properties['Gi* z-score']).toBeTypeOf('number');
});

test('trend inference honors ties, low support and ever-occupied cell masks', async () => {
  expect(getScoreTrend([1, 2, 3, 4, 5, 6, 7]).score).toBeNaN();
  expect(getScoreTrend([1, 1, 1, 1, 1, 1, 1, 1])).toEqual({score: 0, probability: 1});
  expect(getScoreTrend([1, 2, 3, 4, 5, 6, 7, 8]).score).toBeCloseTo(
    27 / Math.sqrt((8 * 7 * 21) / 18)
  );
  const sites = points(
    Array.from({length: 8}, (_, index) =>
      ['0,1', '0.3,1', '1,0', '1,0.3', ...Array<string>(index).fill('0,1')]
        .map(position => position + ',1,' + index)
        .join('\n')
    ).join('\n')
  );
  const trend = await execute(
    'emerging-hot-spots',
    input(sites, {periods: 8, resolution: 4, time: 'time'})
  );
  expect(trend.table).toHaveLength(8);
  expect(trend.features[0].properties['Events']).toBe(36);
  expect(trend.features[5].properties).toMatchObject({
    Events: 0,
    Pattern: 'Outside study',
    'Trend p-value': null
  });
});

test('fitting and held-out diagnostics omit only unsupported values', async () => {
  const run = input(layer);
  const {observations, skipped} = collectObservations(layer, run.rows, {
    field: 'reading',
    gpu: true
  });
  expect(skipped).toBe(1);
  const diagnostics = checkPredictions(
    observations,
    new Float32Array([8, 22, 30, NaN]),
    new Float32Array([1, 4, 0, 0])
  );
  expect(diagnostics.table.map(row => row['Standardized error'])).toEqual([2, -1, null, null]);
  expect(diagnostics.summary[1].value).toBe(0);
  const sites = points('0,0,2,0\n0.1,0.1,1,1\n0.4,0.25,3,2\n0.8,0.2,4,3\n1,1,8,4');
  const fit = await fitPointVariogram(
    collectObservations(sites, input(sites).rows, {field: 'reading'}).observations,
    input(sites)
  );
  expect(fit.variogram.range).toBeGreaterThan(0);
  expect(fit.variogram.sill + fit.variogram.nugget).toBeGreaterThan(0);
});

test('cancellation stops every point operation before publishing a result', async () => {
  for (const tool of pointTools) {
    const run = {...input(layer), signal: AbortSignal.abort()};
    await expect(
      Promise.resolve().then(() => tool.run({...run, values: getToolDefaults(tool, run)}))
    ).rejects.toMatchObject({name: 'AbortError'});
  }
});

test('mixed selections can run GPU tools and warn about finite support at float32 precision', () => {
  const mixed = createLayer(
    {
      name: 'Mixed',
      features: [
        ...layer.features,
        {
          type: 'Feature',
          geometry: {
            type: 'LineString',
            coordinates: [
              [1, 2],
              [3, 4]
            ]
          },
          properties: {reading: 5}
        }
      ]
    },
    'mix'
  );
  const tool = pointTools.find(item => item.id === 'idw-surface')!;
  const selection = {...input(mixed), kind: 'point' as const, rows: [0, 1, 2, 3]};
  const values = {...getToolDefaults(tool, selection), field: 'reading'};
  expect(getToolIssue(tool, selection, values)).toBeUndefined();
  expect(getToolIssue(tool, {...selection, rows: [0, 1, 4]}, values)).toMatch(/minimum/);
  const close = input(points('120,40,1,1\n120.00000001,41,2,2\n120.00000002,42,3,3'));
  expect(getToolIssue(tool, close, values)).toMatch(/longitude/);
});

function adjacentPositive(value: number, steps: bigint) {
  const bytes = new DataView(new ArrayBuffer(8));
  bytes.setFloat64(0, value);
  bytes.setBigUint64(0, bytes.getBigUint64(0) + steps);
  return bytes.getFloat64(0);
}

test.each([
  {bounds: [0, 0, 1, 1], dimension: 50, edgeIndex: 29, longitude: 0.58, latitude: 1 - 0.58},
  {bounds: [10, 10, 10.4, 10.4], dimension: 4, edgeIndex: 1, longitude: 10.1, latitude: 10.3}
] satisfies {
  bounds: PointGrid['bounds'];
  dimension: number;
  edgeIndex: number;
  longitude: number;
  latitude: number;
}[])('point bins own their emitted edges for $dimension cells per axis', ({
  bounds,
  dimension,
  edgeIndex,
  longitude,
  latitude
}) => {
  const grid = {bounds, width: dimension, height: dimension, size: dimension ** 2};
  const index = edgeIndex * dimension + edgeIndex;
  const result = gridResult(grid, input(layer), 'Grid', 'Count', '', () => ({}));
  const edges = getFeatureBounds([result.features[index]]);
  expect(edges[0]).toBe(longitude);
  expect(edges[3]).toBe(latitude);
  expect(cellIndex(grid, [longitude, latitude])).toBe(index);
  expect(cellIndex(grid, [adjacentPositive(longitude, -1n), latitude])).toBe(index - 1);
  expect(cellIndex(grid, [adjacentPositive(longitude, 1n), latitude])).toBe(index);
  expect(cellIndex(grid, [longitude, adjacentPositive(latitude, 1n)])).toBe(index - dimension);
  expect(cellIndex(grid, [longitude, adjacentPositive(latitude, -1n)])).toBe(index);
  expect(cellIndex(grid, [bounds[2], bounds[1]])).toBe(grid.size - 1);
});

test('period comparisons retain small signed contributions in either observation order', async () => {
  for (const {values, total} of [
    {values: [1e16, 1, -1e16], total: 1},
    {values: [1e16, -1e16, 1], total: 1},
    {values: [-1e16, -3, 1e16], total: -3}
  ]) {
    const sites = createLayer(
      {
        name: 'Signed measurements',
        features: [...values, 3].map((reading, index) => ({
          type: 'Feature',
          geometry: {type: 'Point', coordinates: index < 3 ? [0, 1] : [1, 0]},
          properties: {reading, time: index < 3 ? 0 : 2}
        }))
      },
      'signed'
    );
    const comparison = await execute(
      'period-comparison',
      input(sites, {resolution: 4, statistic: 'sum', field: 'reading'})
    );
    expect(comparison.features[0].properties).toMatchObject({Before: total, 'Before count': 3});
  }
});

test('count mode ignores a GeoJSON property with an empty name', async () => {
  const sites = createLayer(
    {
      name: 'Events',
      features: parseMapFeatures(
        JSON.stringify({
          type: 'FeatureCollection',
          features: [2, 3, 4].map((value, index) => ({
            type: 'Feature',
            geometry: {type: 'Point', coordinates: index ? [1, 0] : [0, 1]},
            properties: index === 2 ? {time: index} : {'': value, time: index}
          }))
        })
      )
    },
    'events'
  );
  const run = input(sites, {resolution: 4, statistic: 'count', time: 'time'});
  const {observations} = collectObservations(sites, run.rows, {field: ''});
  expect(observations.map(({value, time}) => [value, time])).toEqual([
    [1, 0],
    [1, 0],
    [1, 0]
  ]);
  const result = await execute('period-comparison', run);
  expect(result.features[0].properties).toMatchObject({Before: 1, 'Before count': 1});
  expect(result.features[15].properties).toMatchObject({After: 2, 'After count': 2});
  const later = points('1,0,2,0', 'Later');
  const comparison = await execute(
    'period-comparison',
    input(sites, {resolution: 4, statistic: 'count', source: 'layers', target: later.id}, later)
  );
  expect(comparison.features[15].properties).toMatchObject({Before: 2, After: 1});
});

test('emerging hot spots accept a required time column with an empty GeoJSON key', async () => {
  const sites = createLayer(
    {
      name: 'Events',
      features: [
        {
          type: 'Feature',
          geometry: {
            type: 'MultiPoint',
            coordinates: Array.from({length: 16}, (_, index) => [
              (index % 4) / 3,
              Math.floor(index / 4) / 3
            ])
          },
          properties: {'': 0}
        },
        ...[1, 8].map((timestamp): MapLayer['features'][number] => ({
          type: 'Feature',
          geometry: {type: 'Point', coordinates: [0, 1]},
          properties: {'': timestamp}
        }))
      ]
    },
    'empty-key-time'
  );
  expect(sites.columns.map(column => column.key)).toEqual(['']);
  const result = await execute('emerging-hot-spots', input(sites, {periods: 8, resolution: 4}));
  expect(result.table?.map(period => period['Events'])).toEqual([16, 1, 0, 0, 0, 0, 0, 1]);
});

test('point time tools use selected numeric timestamps and reject selected mixed timestamps', async () => {
  const events = Array.from(
    {length: 16},
    (_, index) => `${(index % 4) / 3},${Math.floor(index / 4) / 3},1,0.25`
  );
  events.push('0,1,1,1.25', '0,1,1,8.25', '0,1,1,2026-01-01');
  const sites = points(events.join('\n'));
  const settings = input(sites, {resolution: 4, time: 'time'});
  const selection = {...settings, rows: settings.rows.slice(0, -1)};
  const {observations, representation} = collectObservations(sites, selection.rows, {time: 'time'});
  expect(representation).toBe('numeric');
  expect(observations.slice(-2).map(observation => observation.time)).toEqual([1.25, 8.25]);
  const comparison = await execute('period-comparison', selection);
  expect(comparison.source).toContain('split at 4.25');
  expect(comparison.features[0].properties).toMatchObject({'Before count': 2, 'After count': 1});
  const hotspots = await execute('emerging-hot-spots', {
    ...selection,
    values: {...selection.values, periods: 8}
  });
  expect(hotspots.table?.[0]).toMatchObject({Start: '0.25', End: '1.25', Events: 16});
  expect(hotspots.table?.[1]).toMatchObject({Start: '1.25', Events: 1});
  for (const name of ['period-comparison', 'emerging-hot-spots']) {
    await expect(Promise.resolve().then(() => execute(name, settings))).rejects.toThrow(
      /mixes dates \(1 rows\) and numeric times \(18 rows\)/
    );
  }
});

test.each([
  {start: Date.UTC(2026, 0, 1), offset: 43_200_000},
  {start: 2 ** 52 + 1, offset: 1}
])('period comparison publishes the first millisecond of the later half from $start', async ({
  start,
  offset
}) => {
  const events = [start, start + offset, start + offset * 2 + 1].map(
    (time, index) => `${index === 2 ? '1,0' : '0,1'},1,${new Date(time).toISOString()}`
  );
  const result = await execute(
    'period-comparison',
    input(points(events.join('\n')), {resolution: 4, time: 'time'})
  );
  expect(result.source).toContain('split at ' + new Date(start + offset + 1).toISOString());
  expect(result.features[0].properties).toMatchObject({'Before count': 2, 'After count': 0});
  expect(result.features[15].properties).toMatchObject({'Before count': 0, 'After count': 1});
});

test.each([
  {start: 0, step: 1},
  {start: 1_700_000_000_000, step: 1000}
])('emerging hot-spot periods include their starts and final endpoint from $start', async ({
  start,
  step
}) => {
  const boundary = start + 15 * step;
  const end = start + 22 * step;
  const events = Array.from(
    {length: 16},
    (_, index) => `${(index % 4) / 3},${Math.floor(index / 4) / 3},1,${start}`
  );
  events.push(
    ...[adjacentPositive(boundary, -1n), boundary, adjacentPositive(boundary, 1n), end].map(
      timestamp => `0,1,1,${timestamp}`
    )
  );
  const result = await execute(
    'emerging-hot-spots',
    input(points(events.join('\n')), {periods: 22, resolution: 4, time: 'time'})
  );
  expect(result.table?.[14]).toMatchObject({End: String(boundary), Events: 1});
  expect(result.table?.[15]).toMatchObject({Start: String(boundary), Events: 2});
  expect(result.table?.[21]).toMatchObject({End: String(end), Events: 1});
});

test.each([
  {
    start: '2026-01-01T00:00:00.000Z',
    before: '2026-01-01T02:00:00.000Z',
    after: '2026-01-01T02:00:00.001Z',
    end: '2026-01-02T00:00:00.001Z',
    boundary: '2026-01-01T02:00:00.001Z'
  },
  {
    start: '0',
    before: '7200000',
    after: '7200000.5',
    end: '86400001',
    boundary: String(86_400_001 / 12)
  }
])('emerging hot spots assign events at the displayed precision from $start', async ({
  start,
  before,
  after,
  end,
  boundary
}) => {
  const events = Array.from(
    {length: 16},
    (_, index) => `${(index % 4) / 3},${Math.floor(index / 4) / 3},1,${start}`
  );
  events.push(...[before, after, end].map(timestamp => `0,1,1,${timestamp}`));
  const result = await execute(
    'emerging-hot-spots',
    input(points(events.join('\n')), {periods: 12, resolution: 4, time: 'time'})
  );
  expect(result.table?.[0]).toMatchObject({End: boundary, Events: 17});
  expect(result.table?.[1]).toMatchObject({Start: boundary, Events: 1});
  expect(result.table?.[11]).toMatchObject({End: end, Events: 1});
});

test('emerging hot-spot streaks skip untestable middle periods and require a testable final period', async () => {
  for (const finalTestable of [true, false]) {
    const events = [];
    for (let period = 0; period < 8; period++) {
      for (let row = 0; row < 6; row++) {
        for (let column = 0; column < 6; column++) {
          const lastCell = row === 5 && column === 5;
          const concentrated =
            (period === 5 || (period === 7 && finalTestable)) && row < 2 && column < 2;
          const repeat = concentrated || (period < 5 && lastCell) ? 21 : 1;
          const time = period === 7 && lastCell ? 8 : period;
          events.push(...Array<string>(repeat).fill(`${column / 5},${1 - row / 5},1,${time}`));
        }
      }
    }
    const result = await execute(
      'emerging-hot-spots',
      input(points(events.join('\n')), {periods: 8, resolution: 6, time: 'time'})
    );
    expect(result.features[0].properties).toMatchObject({
      Pattern: finalTestable ? 'Consecutive hot' : 'Undetermined',
      'Tested periods': finalTestable ? 7 : 6,
      'Hot periods': finalTestable ? 2 : 1,
      'Cold periods': 0
    });
  }
});

test('kriging preflight and execution bound raster and leave-one-out candidate visits', async () => {
  const sites = createLayer(
    {
      name: 'Dense sample',
      features: [
        {
          type: 'Feature',
          geometry: {
            type: 'MultiPoint',
            coordinates: Array.from({length: 10_000}, (_, index) => [index % 2, index % 2])
          },
          properties: {reading: 1}
        }
      ]
    },
    'dense'
  );
  const kriging = pointTools.find(tool => tool.id === 'kriging-with-diagnostics')!;
  const inverseDistance = pointTools.find(tool => tool.id === 'idw-surface')!;
  const run = input(sites);
  const values = {...getToolDefaults(kriging, run), field: 'reading', resolution: 4, manual: true};
  expect(getToolIssue(inverseDistance, run, getToolDefaults(inverseDistance, run))).toBeUndefined();
  const message = /Kriging could visit .* candidates/;
  expect(getToolIssue(kriging, run, values)).toMatch(message);
  await expect(kriging.run({...run, values})).rejects.toThrow(message);
});

test.each([
  'idw-surface',
  'kriging-with-diagnostics'
])('%s rejects grids with repeated float32 centers in preflight and execution', async name => {
  const sites = points(`100,32,1,0\n${100 + 2 ** -17},${32 + 2 ** -18},2,1`);
  const run = input(sites);
  const tool = pointTools.find(item => item.id === name)!;
  const values = {...getToolDefaults(tool, run), minimum: 2, resolution: 48, manual: true};
  const message = /share a center at float32 precision.*coarser resolution/;
  expect(getToolIssue(tool, run, values)).toMatch(message);
  await expect(tool.run({...run, values})).rejects.toThrow(message);
});

test('dated period boundaries are exact across the Date range and include the final endpoint', () => {
  const start = -8_640_000_000_000_000;
  const end = 8_639_999_999_999_999;
  const boundaries = createTimeBoundaries(start, end, 4, true);
  expect(boundaries).toEqual([start, -4_320_000_000_000_000, 0, 4_320_000_000_000_000, end]);
  expect([-1, 0, 1, end].map(time => findTimePeriod(time, boundaries))).toEqual([1, 2, 2, 3]);
});
