// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, test} from 'vitest';
import type {CPUNearestSegment} from '../../analysis/src/gpu-network/map-matching/nearest-segment/index';
import {requireTestDevice} from '../../analysis/test/utils/require-test-device';
import type {CatalogPosition} from '../src/analysis/catalog-geojson';
import {snapCatalogPointsOnGpu} from '../src/analysis/catalog-gpu-snapping';
import {buildNetworkGraph, type CatalogNetworkParameters} from '../src/analysis/catalog-network';
import {
  PRECISION_LINES,
  PRECISION_POINTS,
  PRECISION_RADIUS,
  PRECISION_SEGMENTS,
  referenceNearestSegment
} from './catalog-snap-float64-reference';

const PARAMETERS: CatalogNetworkParameters = {
  coordinateSystem: 'planar',
  snapTolerance: 0,
  splitAtSharedVertices: true,
  costMode: 'length',
  forwardCostProperty: '',
  reverseCostProperty: '',
  onewayProperty: ''
};

test('GPU snap readback rechecks float32 ties at the original inclusive radius', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = buildNetworkGraph(PRECISION_LINES, PARAMETERS, 2);
  const searches: string[] = [];
  const snapped = await snapCatalogPointsOnGpu(
    {device},
    graph,
    PRECISION_POINTS,
    PRECISION_RADIUS,
    {
      spatialIndex: 'scan',
      onSearch: search => searches.push(search)
    }
  );
  expect(searches).toEqual(['scan']);
  const expected = PRECISION_POINTS.map(point =>
    referenceNearestSegment(PRECISION_SEGMENTS, point, PRECISION_RADIUS)
  );
  expect(expected.map(result => result?.segment.edgeIndex)).toEqual([0, 1]);
  // This fixture uses exact binary64 distances and fractions, including the radius itself.
  expect(snapped).toEqual(
    expected.map(
      (result, index) =>
        result && {
          edge: result.segment.edgeIndex,
          fraction: result.fraction,
          distance: result.distance,
          position: [PRECISION_POINTS[index][0], result.segment.start[1]]
        }
    )
  );
  const below = PRECISION_RADIUS - 2 ** -49;
  expect(
    PRECISION_POINTS.map(point => referenceNearestSegment(PRECISION_SEGMENTS, point, below))
  ).toEqual([null, null]);
  expect(await snapCatalogPointsOnGpu({device}, graph, PRECISION_POINTS, below)).toEqual([
    null,
    null
  ]);
});

test('ordinary interior GPU hits keep the float32 fraction and distance words', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const segment: CPUNearestSegment = {edgeIndex: 0, endIndex: 1, start: [0, 0], end: [8, 0]};
  const graph = buildNetworkGraph(
    {
      type: 'FeatureCollection',
      features: [{geometry: {type: 'LineString', coordinates: [segment.start, segment.end]}}]
    },
    PARAMETERS,
    1
  );
  const point: CatalogPosition = [1.25 + 2 ** -26, 1.125 + 2 ** -26];
  const oracle = referenceNearestSegment([segment], point, 4)!;
  const [result, miss] = await snapCatalogPointsOnGpu({device}, graph, [point, [0, 10]], 4);
  expect(result?.edge).toBe(oracle.segment.edgeIndex);
  // Float32 packs the point as [1.25, 1.125]. Both kernel outputs are exactly representable.
  expect(result).toEqual({edge: 0, fraction: 0.15625, distance: 1.125, position: [1.25, 0]});
  expect(result?.fraction).not.toBe(oracle.fraction);
  expect(result?.distance).not.toBe(oracle.distance);
  expect(miss).toBeNull();
});

test('GPU snapping uses the original midpoint when packing collapses the segment endpoints', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const segment: CPUNearestSegment = {
    edgeIndex: 0,
    endIndex: 1,
    start: [500_000, 0],
    end: [500_000 + 1 / 128, 0]
  };
  const point: CatalogPosition = [500_000 + 1 / 256, 5];
  expect(Math.fround(segment.start[0])).toBe(Math.fround(segment.end[0]));
  const graph = buildNetworkGraph(
    {
      type: 'FeatureCollection',
      features: [{geometry: {type: 'LineString', coordinates: [segment.start, segment.end]}}]
    },
    PARAMETERS,
    1
  );
  const oracle = referenceNearestSegment([segment], point, 20);
  expect(oracle?.fraction).toBe(0.5);
  expect(oracle?.distance).toBe(5);
  expect(await snapCatalogPointsOnGpu({device}, graph, [point], 20)).toEqual([
    {edge: 0, fraction: 0.5, distance: 5, position: [point[0], 0]}
  ]);
});

test.each([
  false,
  true
])('GPU snapping restores an interior foot rounded to a packed endpoint (reversed: %s)', async reversed => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const left: CatalogPosition = [500_000, 0];
  const right: CatalogPosition = [500_000 + 5 / 128, 0];
  const point: CatalogPosition = [500_000 + 1 / 64, 5];
  expect(Math.fround(right[0]) - Math.fround(left[0])).toBe(1 / 32);
  expect(Math.fround(point[0])).toBe(Math.fround(left[0]));
  const segment: CPUNearestSegment = {
    edgeIndex: 0,
    endIndex: 1,
    start: reversed ? right : left,
    end: reversed ? left : right
  };
  const graph = buildNetworkGraph(
    {
      type: 'FeatureCollection',
      features: [{geometry: {type: 'LineString', coordinates: [segment.start, segment.end]}}]
    },
    PARAMETERS,
    1
  );
  const expectedFraction = reversed ? 3 / 5 : 2 / 5;
  const oracle = referenceNearestSegment([segment], point, 20);
  expect(oracle?.fraction).toBeCloseTo(expectedFraction, 15);
  const [snapped] = await snapCatalogPointsOnGpu({device}, graph, [point], 20);
  expect(snapped?.edge).toBe(0);
  expect(snapped?.fraction).toBeCloseTo(expectedFraction, 15);
  expect(snapped?.distance).toBe(oracle?.distance);
  expect(snapped?.distance).toBe(5);
  expect(snapped?.position).toEqual([point[0], 0]);
});
