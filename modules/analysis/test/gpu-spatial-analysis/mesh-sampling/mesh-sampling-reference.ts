// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getPhilox4x32, PHILOX_PURPOSES} from '../../../src/analysis-core/kernels/philox-random';
import type {SamplingTuple} from './mesh-sampling-fixture';

/** Ground-truth 3D area in binary64, with no area quantization or parallel prefix. */
export function getMeshAreaReference(
  positions: readonly SamplingTuple[],
  triangles: readonly SamplingTuple[],
  liveVertexCount: number
): number[] {
  return triangles.map(triangle => {
    if (triangle.some(row => row < 0 || row >= liveVertexCount)) return 0;
    const [first, second, third] = triangle.map(row => positions[row]);
    if ([first, second, third].some(vertex => vertex.some(value => !Number.isFinite(value))))
      return 0;
    const firstEdge = second.map((value, axis) => value - first[axis]);
    const secondEdge = third.map((value, axis) => value - first[axis]);
    return (
      Math.hypot(
        firstEdge[1] * secondEdge[2] - firstEdge[2] * secondEdge[1],
        firstEdge[2] * secondEdge[0] - firstEdge[0] * secondEdge[2],
        firstEdge[0] * secondEdge[1] - firstEdge[1] * secondEdge[0]
      ) / 2
    );
  });
}

/** Serial inverse area CDF plus a double-precision affine triangle evaluation. */
export function createMeshSamplingReference(
  positions: readonly SamplingTuple[],
  triangles: readonly SamplingTuple[],
  liveVertexCount: number,
  liveTriangleCount: number
) {
  const areas = getMeshAreaReference(
    positions,
    triangles.slice(0, liveTriangleCount),
    liveVertexCount
  );
  let total = 0;
  const prefix = areas.map(area => (total += area));
  return (areaDraw: number, firstDraw: number, secondDraw: number) => {
    const sourceTriangleRow = prefix.findIndex(boundary => areaDraw * total < boundary);
    if (sourceTriangleRow === -1) return null;
    const [first, second, third] = triangles[sourceTriangleRow].map(row => positions[row]);
    const reflected = firstDraw + secondDraw > 1;
    const secondWeight = reflected ? 1 - firstDraw : firstDraw;
    const thirdWeight = reflected ? 1 - secondDraw : secondDraw;
    return {
      sourceTriangleRow,
      barycentricCoordinates: [1 - secondWeight - thirdWeight, secondWeight, thirdWeight],
      positions: first.map(
        (value, axis) =>
          value + secondWeight * (second[axis] - value) + thirdWeight * (third[axis] - value)
      )
    };
  };
}

/** Shares the established generator while keeping CDF lookup and geometry independent. */
export function getMeshSamplingDraws(
  seed: number,
  scenario: number,
  sampleId: number
): SamplingTuple {
  const [areaWord, firstWord, secondWord] = getPhilox4x32(
    [sampleId, 0, 0, PHILOX_PURPOSES.counterRandomStream.id],
    [seed, scenario]
  );
  return [areaWord / 2 ** 32, (firstWord >>> 8) / 2 ** 24, (secondWord >>> 8) / 2 ** 24];
}
