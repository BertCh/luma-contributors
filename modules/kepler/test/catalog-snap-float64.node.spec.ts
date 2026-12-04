// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {computeNearestSegmentOnCPU as computePublishedNearestSegmentOnCPU} from '@luma-contributors/analysis/gpu-network';
import {expect, test} from 'vitest';
import {getBinary64Units} from '../../analysis/src/analysis-core/kernels/binary64-units';
import {getExactSegmentDistanceSquared} from '../../analysis/src/analysis-core/kernels/exact-segment-distance';
import {
  computeNearestSegmentOnCPU,
  getCPUNearestSegmentProjection,
  type CPUNearestSegment
} from '../../analysis/src/gpu-network/map-matching/nearest-segment/index';
import {getCatalogBinding, runCatalogOperation} from '../src/analysis/catalog-bindings';
import type {CatalogFeatureCollection, CatalogPosition} from '../src/analysis/catalog-geojson';
import {
  PRECISION_LINES,
  PRECISION_POINTS,
  PRECISION_RADIUS,
  PRECISION_SEGMENTS,
  referenceNearestSegment
} from './catalog-snap-float64-reference';

test('the GPU network package exposes the standalone snapping twin to Kepler', () => {
  expect(computePublishedNearestSegmentOnCPU).toBe(computeNearestSegmentOnCPU);
});

test('the shared binary64 lattice preserves signs and the normal-to-subnormal boundary', () => {
  const minimumNormal = 2 ** -1022;
  const cases = [
    [-0, 0n],
    [Number.MIN_VALUE, 1n],
    [-Number.MIN_VALUE, -1n],
    [minimumNormal - Number.MIN_VALUE, (1n << 52n) - 1n],
    [minimumNormal, 1n << 52n],
    [-1, -(1n << 1074n)],
    [Number.MAX_VALUE, ((1n << 53n) - 1n) << 2045n]
  ] as const;
  for (const [value, expected] of cases) {
    expect(getBinary64Units(value)).toBe(expected);
  }

  // The foot of (2, 0) on the diagonal is (1, 1) in lattice units.
  const span = 2 * Number.MIN_VALUE;
  const {numerator, denominator} = getExactSegmentDistanceSquared([span, 0], [0, 0], [span, span]);
  expect(numerator).toBe(2n * denominator);
});

test('nearest-segment pruning preserves inclusive endpoint and degenerate hits and row ties', () => {
  const segments = [
    {edgeIndex: 9, endIndex: 1, start: [8, 0], end: [0, 0], label: 'reverse'},
    {edgeIndex: 2, endIndex: 4, start: [0, 0], end: [8, 0], label: 'later segment'},
    {edgeIndex: 2, endIndex: 1, start: [0, 0], end: [8, 0], label: 'first segment'},
    {edgeIndex: 0, endIndex: 1, start: [20, 20], end: [20, 20], label: 'point'},
    {edgeIndex: 1, endIndex: 1, start: [16, 0], end: [16, 8], label: 'vertical'},
    {edgeIndex: 3, endIndex: 1, start: [8, 8], end: [12, 12], label: 'diagonal'}
  ] as const satisfies readonly (CPUNearestSegment & {label: string})[];
  const cases: readonly {point: CatalogPosition; radius: number}[] = [
    {point: [2, 2], radius: 2},
    {point: [-3, -4], radius: 5},
    {point: [11, -4], radius: 5},
    {point: [23, 24], radius: 5},
    {point: [23, 24], radius: 5 - 2 ** -50},
    {point: [18, 3], radius: 2},
    {point: [9, 11], radius: 2}
  ];
  for (const {point, radius} of cases) {
    const expected = referenceNearestSegment(segments, point, radius);
    for (const seed of [undefined, segments[0], segments[1], segments[3]]) {
      const found = computeNearestSegmentOnCPU(segments, point, radius, seed);
      if (expected) {
        expect(found?.segment).toBe(expected.segment);
        expect(found?.fraction).toBeCloseTo(expected.fraction, 14);
        expect(found?.distance).toBeCloseTo(expected.distance, 14);
      } else {
        expect(found).toBeNull();
      }
    }
  }
  expect(computeNearestSegmentOnCPU(segments, [2, 2], 2, segments[0])).toEqual({
    segment: segments[2],
    fraction: 1 / 4,
    distance: 2
  });
  expect(computeNearestSegmentOnCPU(segments, [20, 20], 0)).toEqual({
    segment: segments[3],
    fraction: 0,
    distance: 0
  });
});

test('zero-radius snapping requires a closed segment witness on the original coordinates', () => {
  const segment: CPUNearestSegment = {edgeIndex: 4, endIndex: 3, start: [0, 0], end: [1, 1]};
  const expected = {segment, fraction: 0.5, distance: 0};
  expect(referenceNearestSegment([segment], [0.5, 0.5], 0)).toEqual(expected);
  expect(referenceNearestSegment([segment], [0.5, 0.5 + 2 ** -53], 0)).toBeNull();
  expect(referenceNearestSegment([segment], [2, 2], 0)).toBeNull();
  expect(computeNearestSegmentOnCPU([segment], [0.5, 0.5], 0)).toEqual(expected);
  expect(computeNearestSegmentOnCPU([segment], [0.5, 0.5 + 2 ** -53], 0)).toBeNull();
  expect(computeNearestSegmentOnCPU([segment], [2, 2], 0)).toBeNull();
  expect(computeNearestSegmentOnCPU([segment], [NaN, 0], 1)).toBeNull();
  expect(computeNearestSegmentOnCPU([segment], [0, 0], -1)).toBeNull();
  expect(computeNearestSegmentOnCPU([segment], [0, 0], NaN)).toBeNull();
  expect(computeNearestSegmentOnCPU([], [0, 0], 1)).toBeNull();
  expect(computeNearestSegmentOnCPU([segment], [1, 2], Infinity)).toEqual({
    segment,
    fraction: 1,
    distance: 1
  });
  const invalid = {...segment, start: [NaN, 0] as const};
  expect(computeNearestSegmentOnCPU([invalid, segment], [0, 0], 1, invalid)?.segment).toBe(segment);
});

test('determinant cancellation preserves a positive distance and rejects a smaller radius', () => {
  const magnitude = 2 ** 27;
  const segment: CPUNearestSegment = {
    edgeIndex: 0,
    endIndex: 1,
    start: [0, 0],
    end: [magnitude + 1, magnitude]
  };
  const point: CatalogPosition = [magnitude, magnitude - 1];
  // The perpendicular determinant is N² − (N + 1)(N − 1) = 1 before rounding.
  const distance = 1 / Math.hypot(magnitude + 1, magnitude);
  expect(distance).toBeGreaterThan(1e-9);
  expect(computeNearestSegmentOnCPU([segment], point, 1e-9)).toBeNull();
  const hit = computeNearestSegmentOnCPU([segment], point, 1e-8);
  expect(hit?.segment).toBe(segment);
  expect(hit!.distance / distance).toBeCloseTo(1, 14);
});

test('an endpoint and an interior projection at the same exact distance tie by edge row', () => {
  const endpoint: CPUNearestSegment = {edgeIndex: 0, endIndex: 1, start: [1, 1], end: [1, 2]};
  const interior: CPUNearestSegment = {edgeIndex: 1, endIndex: 1, start: [0, 0], end: [2, 2]};
  const point: CatalogPosition = [2, 0];
  // Both feet are [1, 1], so both squared distances are exactly 2.
  for (const segments of [
    [endpoint, interior],
    [interior, endpoint]
  ]) {
    const result = computeNearestSegmentOnCPU(segments, point, 2);
    expect(result?.segment).toBe(endpoint);
    expect(result?.fraction).toBe(0);
    expect(result?.distance).toBeCloseTo(Math.SQRT2, 15);
  }
  expect(
    computeNearestSegmentOnCPU([endpoint, interior], point, Math.SQRT2 - Number.EPSILON)
  ).toBeNull();
  // The endpoints differ by one binary64 step. Overlapping error bounds alone do not make a tie.
  const farther: CPUNearestSegment = {...endpoint, start: [1, 1 + Number.EPSILON]};
  expect(computeNearestSegmentOnCPU([farther, interior], point, 2)?.segment).toBe(interior);
});

test('coincident diagonal roads share zero distance in both directions', () => {
  const forward: CPUNearestSegment = {edgeIndex: 0, endIndex: 1, start: [0, 0], end: [49, 49]};
  const reverse = {edgeIndex: 1, endIndex: 1, start: forward.end, end: forward.start};
  expect(computeNearestSegmentOnCPU([reverse], [1, 1], 0.5)).toEqual({
    segment: reverse,
    fraction: 48 / 49,
    distance: 0
  });
  expect(computeNearestSegmentOnCPU([reverse, forward], [1, 1], 0.5, reverse)).toEqual({
    segment: forward,
    fraction: 1 / 49,
    distance: 0
  });
});

test.each([
  2 ** -600,
  2 ** 600
])('keeps a nondegenerate fraction for a segment of length %s', length => {
  const segment: CPUNearestSegment = {edgeIndex: 0, endIndex: 1, start: [0, 0], end: [length, 0]};
  expect(computeNearestSegmentOnCPU([segment], [length / 2, 1], 1)).toEqual({
    segment,
    fraction: 0.5,
    distance: 1
  });
});

test('the host skips an interior projection whose rescaled dot product overflows', () => {
  const segment: CPUNearestSegment = {
    edgeIndex: 0,
    endIndex: 1,
    start: [0, 0],
    end: [1e308, 1e308]
  };
  const point: CatalogPosition = [9e307, 9e307];
  expect(getCPUNearestSegmentProjection(point, segment)).toEqual({fraction: NaN, distance: NaN});
  expect(computeNearestSegmentOnCPU([segment], point, 0)).toBeNull();
});

test('snap, flow and cost bindings use the original coordinates even when float32 collapses two fixes', () => {
  const origins: CatalogFeatureCollection = {
    type: 'FeatureCollection',
    features: PRECISION_POINTS.map((coordinates, index) => ({
      id: `origin-${index}`,
      geometry: {type: 'Point', coordinates}
    }))
  };
  const destinations: CatalogFeatureCollection = {
    type: 'FeatureCollection',
    features: [25, 80].map(horizontal => ({
      id: `destination-${horizontal}`,
      geometry: {type: 'Point', coordinates: [horizontal, 500_020]}
    }))
  };
  const expected = PRECISION_POINTS.map(point =>
    referenceNearestSegment(PRECISION_SEGMENTS, point, PRECISION_RADIUS)
  );
  expect(expected.map(result => result?.segment.edgeIndex)).toEqual([0, 1]);
  expect(Math.fround(PRECISION_POINTS[0][1])).toBe(Math.fround(PRECISION_POINTS[1][1]));
  const parameters = {coordinateSystem: 'planar', maximumSnapDistance: PRECISION_RADIUS};
  const snap = runCatalogOperation(getCatalogBinding('network-snap-points')!, parameters, {
    lines: PRECISION_LINES,
    points: origins
  });
  const snapColumns = snap.tables[0].columns;
  expect(snapColumns['source_id']).toEqual(['origin-0', 'origin-1']);
  expect(snapColumns['edge_source_id']).toEqual(['lower-road', 'upper-road']);
  expect(snapColumns['fraction']).toEqual(expected.map(result => result?.fraction));
  expect(snapColumns['distance']).toEqual(expected.map(result => result?.distance));

  // The roads have no common node. The upper road's destinations are 25 and 30 units from x=50.
  const inputs = {lines: PRECISION_LINES, origins, destinations};
  const flow = runCatalogOperation(
    getCatalogBinding('network-flow-aggregation')!,
    parameters,
    inputs
  );
  const flowPairs = flow.tables[1].columns;
  expect(flowPairs['origin_id']).toEqual(['origin-0', 'origin-1']);
  expect(flowPairs['destination_id']).toEqual(['destination-25', 'destination-80']);
  expect(flowPairs['status']).toEqual(['unreachable', 'ok']);
  expect(flowPairs['cost'][0]).toBeNull();
  expect(flowPairs['cost'][1]).toBeCloseTo(30, 12);

  const costs = runCatalogOperation(getCatalogBinding('network-cost-matrix')!, parameters, inputs);
  const costPairs = costs.tables[0].columns;
  expect(costPairs['pair_id']).toEqual(['0:0', '0:1', '1:0', '1:1']);
  expect(costPairs['status']).toEqual(['unreachable', 'unreachable', 'ok', 'ok']);
  expect(costPairs['total_cost'].slice(0, 3)).toEqual([null, null, 25]);
  expect(costPairs['total_cost'][3]).toBeCloseTo(30, 12);
});
