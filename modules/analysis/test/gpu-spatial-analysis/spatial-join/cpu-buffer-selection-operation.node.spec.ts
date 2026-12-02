// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, expectTypeOf, it} from 'vitest';
import {
  computeBufferSelectionOnCPU,
  type CPUBufferSelectionResult
} from '../../../src/gpu-spatial-analysis/spatial-join';

const points = {
  kind: 'points' as const,
  positions: Float32Array.of(4, 3, 1, 1),
  featureOffsets: Uint32Array.of(0, 2),
  sourceIds: Uint32Array.of(23)
};
const options = {candidateCapacity: 2, matchCapacity: 1};

it('returns typed compact IDs and distances for a multipart point query', () => {
  const result = computeBufferSelectionOnCPU(
    {points, features: {kind: 'points', positions: Float32Array.of(0, 1)}, radius: 1},
    options
  );
  const ids: Uint32Array = result.ids;
  const distances: Float32Array = result.distances;
  expectTypeOf(result).toEqualTypeOf<CPUBufferSelectionResult>();
  expect(ids).toEqual(Uint32Array.of(23));
  expect(distances).toEqual(Float32Array.of(1));
});

it('rejects polygon references', () => {
  const features = {
    kind: 'polygons' as const,
    positions: Float32Array.of(0, 0, 2, 0, 1, 2),
    featureOffsets: Uint32Array.of(0, 1),
    polygonOffsets: Uint32Array.of(0, 1),
    ringOffsets: Uint32Array.of(0, 3)
  };
  expect(() =>
    // @ts-expect-error Reference geometry must be individual point rows or explicit segments.
    computeBufferSelectionOnCPU({points, features, radius: 1}, options)
  ).toThrow(/CPUBufferSelection.*features.*individual point rows/);
});

it('rejects multipart point references', () => {
  expect(() =>
    // @ts-expect-error Feature offsets are only supported for the query points.
    computeBufferSelectionOnCPU({points, features: points, radius: 1}, options)
  ).toThrow(/CPUBufferSelection.*features.*individual point rows/);
});
