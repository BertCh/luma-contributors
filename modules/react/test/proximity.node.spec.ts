// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import {parseMapFeatures} from '../src/map/features';
import {measureDistance} from '../src/map/projection';
import {runMapAnalysis, type SuitabilityOperation} from '../src/workspace/operations';
import {createLayer} from '../src/workspace/session';

function sites(name: string, records: string) {
  return createLayer(
    {name, features: parseMapFeatures('lon,lat,name,size,cost\n' + records)},
    name
  );
}

const origins = sites('Origins', '179.9,10,West,1,3\n0,0,Middle,2,2\n34,12,East,3,1');
const target = sites(
  'Target',
  '-179.9,10,Across,2,1\n179.9,-10,Mirror,4,1\n1,0,First,6,1\n-1,0,Second,,1'
);

test('nearest crosses the date line, rejects the reflected latitude and resolves exact ties in original order', async () => {
  const nearest = await runMapAnalysis(origins, {type: 'nearest', target}, [1, 0]);
  expect(nearest.style?.field).toBe('nearestMeters');
  expect(nearest.features[0].properties).toMatchObject({nearestIndex: 2, nearestLabel: 'First'});
  expect(nearest.features[0].properties['nearestMeters']).toBeCloseTo(111195.08, 2);
  expect(nearest.features[1].properties).toMatchObject({nearestIndex: 0, nearestLabel: 'Across'});
  expect(nearest.features[1].properties['nearestMeters']).toBeCloseTo(21901.16, 1);
  expect(nearest.features[1].geometry).toBe(origins.features[0].geometry);
  expect(origins.features[0].properties).not.toHaveProperty('nearestMeters');
  const antipode = sites('Antipode', '180,0,Opposite,0,1');
  const far = await runMapAnalysis(origins, {type: 'nearest', target: antipode}, [1]);
  expect(far.features[0].properties['nearestMeters']).toBeCloseTo(Math.PI * 6371008.8);
});

test('same-layer search excludes self, retains coincident neighbors and uses original indices through a shuffled subset', async () => {
  const layer = sites('Sites', '0,0,A,5,1\n0,0,B,6,1\n0,0,C,7,1\n1,0,D,8,1');
  const nearest = await runMapAnalysis(layer, {type: 'nearest', target: layer}, [3, 2, 1]);
  expect(nearest.features.map(feature => feature.properties['nearestIndex'])).toEqual([1, 1, 2]);
  expect(nearest.features[2].properties['nearestMeters']).toBe(0);
  const counts = await runMapAnalysis(
    layer,
    {type: 'catchment', target: layer, meters: 50, field: 'size'},
    [3, 2, 1]
  );
  expect(counts.features.map(feature => feature.properties['nearbyCount'])).toEqual([0, 1, 1]);
  expect(counts.features.map(feature => feature.properties['nearbySum'])).toEqual([null, 6, 7]);
  await expect(runMapAnalysis(layer, {type: 'nearest', target: layer}, [2])).rejects.toThrow(
    /other target/
  );
  await expect(runMapAnalysis(layer, {type: 'nearest', target: layer}, [2, 2])).rejects.toThrow(
    /unique/
  );
});

test('catchments include the boundary and distinguish missing measurements, absent targets and zero values', async () => {
  const meters = measureDistance([
    [0, 0],
    [1, 0]
  ]);
  const summary = await runMapAnalysis(origins, {type: 'catchment', target, meters, field: 'size'});
  expect(summary.style?.field).toBe('nearbyMean');
  expect(summary.features[1].properties).toMatchObject({
    nearbyCount: 2,
    nearbyValid: 1,
    nearbySum: 6,
    nearbyMean: 6,
    nearbyMin: 6,
    nearbyMax: 6
  });
  expect(summary.features[2].properties).toMatchObject({
    nearbyCount: 0,
    nearbyValid: 0,
    nearbySum: null,
    nearbyMean: null,
    nearbyMin: null,
    nearbyMax: null
  });
  const zero = sites('Zero', '0,0,A,0,1\n0,0,B,,1');
  const result = await runMapAnalysis(
    origins,
    {type: 'catchment', target: zero, meters: 1, field: 'size'},
    [1]
  );
  expect(result.features[0].properties).toMatchObject({
    nearbyCount: 2,
    nearbyValid: 1,
    nearbySum: 0,
    nearbyMean: 0
  });
  const counts = await runMapAnalysis(
    origins,
    {type: 'catchment', target, meters: meters - 1},
    [1]
  );
  expect(counts.features[0].properties['nearbyCount']).toBe(0);
  expect(counts.features[0].properties).not.toHaveProperty('nearbySum');
});

test('bounding-box centers count multipart targets once, with compensated summation', async () => {
  const layer = createLayer(
    {
      name: 'Pairs',
      features: [
        {
          type: 'Feature',
          properties: {},
          geometry: {
            type: 'MultiPoint',
            coordinates: [
              [-2, 0],
              [2, 0]
            ]
          }
        }
      ]
    },
    'pairs'
  );
  const count = await runMapAnalysis(origins, {type: 'catchment', target: layer, meters: 1}, [1]);
  expect(count.features[0].properties['nearbyCount']).toBe(1);
  const measurements = sites('Measurements', '0,0,A,1e16,1\n0,0,B,1,1\n0,0,C,-1e16,1');
  const summary = await runMapAnalysis(layer, {
    type: 'catchment',
    target: measurements,
    meters: 1,
    field: 'size'
  });
  expect(summary.features[0].properties['nearbySum']).toBe(1);
});

test('invalid and canceled queries never publish partial data', async () => {
  const operation = {type: 'catchment', target, meters: 1000} as const;
  await expect(runMapAnalysis(origins, {...operation, meters: 0})).rejects.toThrow(/positive/);
  await expect(runMapAnalysis(origins, {...operation, field: 'name'})).rejects.toThrow(/numeric/);
  const reports: number[][] = [];
  const result = await runMapAnalysis(origins, operation, undefined, {
    onProgress: (completed, total) => reports.push([completed, total])
  });
  expect(reports.at(-1)).toEqual([3, 3]);
  await expect(runMapAnalysis(createLayer(result, 'copy'), operation)).rejects.toThrow(
    /already exists/
  );
  const controller = new AbortController();
  await expect(
    runMapAnalysis(origins, operation, undefined, {
      signal: controller.signal,
      onProgress: () => controller.abort()
    })
  ).rejects.toMatchObject({name: 'AbortError'});
  await expect(
    runMapAnalysis(origins, operation, undefined, {signal: controller.signal})
  ).rejects.toMatchObject({name: 'AbortError'});
});

const suitability: SuitabilityOperation = {
  type: 'suitability',
  first: 'size',
  second: 'cost',
  firstWeight: 60,
  invertSecond: true
};

test('suitability scales complete filtered pairs only and supports lower-is-better criteria', async () => {
  const layer = sites(
    'Options',
    '0,0,A,10,40\n1,1,B,20,20\n2,2,C,30,100\n3,3,D,999,\n4,4,E,500,900'
  );
  const scored = await runMapAnalysis(layer, suitability, [2, 1, 3, 0]);
  expect(scored.features.map(feature => feature.properties['suitabilityScore'])).toEqual([
    60,
    70,
    null,
    30
  ]);
  expect(scored.style?.field).toBe('suitabilityScore');
  expect(scored.source).toContain('60% size ↑ + 40% cost ↓');
  expect(layer.features[0].properties).not.toHaveProperty('suitabilityScore');
  const huge = createLayer(
    {
      name: 'Extremes',
      features: [-1e308, 0, 1e308].map((size, index) => ({
        type: 'Feature',
        geometry: {type: 'Point', coordinates: [index, index]},
        properties: {size, cost: 1}
      }))
    },
    'extremes'
  );
  const scores = await runMapAnalysis(huge, {...suitability, firstWeight: 100});
  expect(scores.features.map(feature => feature.properties['suitabilityScore'])).toEqual([
    0, 50, 100
  ]);
  await expect(runMapAnalysis(huge, suitability)).rejects.toThrow(/variation/);
  await expect(runMapAnalysis(layer, {...suitability, firstWeight: 101})).rejects.toThrow(/weight/);
  await expect(runMapAnalysis(layer, suitability, [3])).rejects.toThrow(/both criteria/);
  await expect(runMapAnalysis(createLayer(scored, 'scored'), suitability)).rejects.toThrow(
    /already/
  );
});

test('indexed searches agree with exhaustive distances across both hemispheres and near the poles', async () => {
  const positions = Array.from({length: 155}, (_, index) => [
    ((index * 137) % 360) - 180,
    ((index * 73) % 181) - 90
  ]);
  const globe = sites(
    'World',
    positions
      .map(([longitude, latitude], index) =>
        [longitude, latitude, 'Site ' + index, index, 0].join(',')
      )
      .join('\n')
  );
  const nearest = await runMapAnalysis(globe, {type: 'nearest', target: globe});
  const meters = 2_000_000;
  const catchments = await runMapAnalysis(globe, {
    type: 'catchment',
    target: globe,
    meters,
    field: 'size'
  });
  for (const [row, origin] of positions.entries()) {
    const distances = positions.map((position, index) =>
      index === row ? Infinity : measureDistance([origin, position])
    );
    const minimum = Math.min(...distances);
    const nearby = distances.flatMap((value, index) => (value <= meters ? [index] : []));
    expect(nearest.features[row].properties).toMatchObject({
      nearestIndex: distances.indexOf(minimum),
      nearestMeters: minimum
    });
    expect(catchments.features[row].properties).toMatchObject({
      nearbyCount: nearby.length,
      nearbySum: nearby.length ? nearby.reduce((sum, index) => sum + index, 0) : null
    });
  }
});

test('dense catchments fail at the candidate limit instead of returning a partial layer', async () => {
  const dense = createLayer(
    {
      name: 'Dense sites',
      features: Array.from({length: 2237}, () => origins.features[0])
    },
    'dense'
  );
  await expect(
    runMapAnalysis(dense, {type: 'catchment', target: dense, meters: 1})
  ).rejects.toThrow(/5 million index candidates/);
});
