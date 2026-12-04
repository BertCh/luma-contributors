// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';

export type ContactVector = readonly [number, number, number];
type Triangle = readonly [ContactVector, ContactVector, ContactVector];

function subtract(first: ContactVector, second: ContactVector): ContactVector {
  return [first[0] - second[0], first[1] - second[1], first[2] - second[2]];
}

function addScaled(first: ContactVector, second: ContactVector, scale: number): ContactVector {
  return [first[0] + second[0] * scale, first[1] + second[1] * scale, first[2] + second[2] * scale];
}

function dot(first: ContactVector, second: ContactVector): number {
  return first[0] * second[0] + first[1] * second[1] + first[2] * second[2];
}

function squaredDistance(first: ContactVector, second: ContactVector): number {
  const difference = subtract(first, second);
  return dot(difference, difference);
}

function closestPoint(center: ContactVector, triangle: Triangle): ContactVector {
  const [first, second, third] = triangle;
  const firstEdge = subtract(second, first);
  const otherEdge = subtract(third, first);
  const offset = subtract(center, first);
  // Solve the least-squares projection in barycentric coordinates. If that projection
  // is outside the triangle, its constrained minimizer is on one of the three segments.
  const firstSquared = dot(firstEdge, firstEdge);
  const otherSquared = dot(otherEdge, otherEdge);
  const mixed = dot(firstEdge, otherEdge);
  const determinant = firstSquared * otherSquared - mixed * mixed;
  const firstProjection = dot(firstEdge, offset);
  const otherProjection = dot(otherEdge, offset);
  const firstWeight = (firstProjection * otherSquared - otherProjection * mixed) / determinant;
  const otherWeight = (otherProjection * firstSquared - firstProjection * mixed) / determinant;
  if (firstWeight >= 0 && otherWeight >= 0 && firstWeight + otherWeight <= 1) {
    return addScaled(addScaled(first, firstEdge, firstWeight), otherEdge, otherWeight);
  }
  let closest = first;
  for (const [edgeStart, edgeEnd] of [
    [first, second],
    [second, third],
    [third, first]
  ] as const) {
    const edge = subtract(edgeEnd, edgeStart);
    const parameter = dot(subtract(center, edgeStart), edge) / dot(edge, edge);
    const point = addScaled(edgeStart, edge, Math.max(0, Math.min(1, parameter)));
    if (squaredDistance(center, point) < squaredDistance(center, closest)) closest = point;
  }
  return closest;
}

export type RockfallContactCase = {
  grid: GPURasterMetadata;
  heights: readonly number[];
  radius: number;
  first: ContactVector;
  last: ContactVector;
  mask?: readonly number[];
};

/**
 * Exhaustive float64 oracle for tiny DEMs. It measures point-to-triangle distance and uses
 * convex minimization followed by a bracketed entry search, independent of the shader's roots,
 * interval traversal and halo. Inputs use local XY and already rebased heights. The caller can
 * bound the search to an independently established observable prefix of the segment.
 */
export function findRockfallContact(
  {grid, heights, radius, first, last, mask}: RockfallContactCase,
  endFraction = 1
): {fraction: number; point: ContactVector} | undefined {
  const {width, height, affine} = grid;
  const movement = subtract(last, first);
  const radiusSquared = radius ** 2;
  const centerAt = (fraction: number) => addScaled(first, movement, fraction);
  const vertex = (index: number): ContactVector => {
    const column = index % width;
    const row = Math.floor(index / width);
    return [
      column * affine[0] + row * affine[1],
      column * affine[3] + row * affine[4],
      heights[index]
    ];
  };
  let earliest: {fraction: number; point: ContactVector} | undefined;
  for (let row = 0; row < height - 1; row++) {
    for (let column = 0; column < width - 1; column++) {
      const origin = row * width + column;
      const diagonal = origin + width + 1;
      for (const middle of [origin + 1, origin + width]) {
        const indices = [origin, middle, diagonal] as const;
        if (indices.some(index => mask?.[index] === 0 || !Number.isFinite(heights[index])))
          continue;
        const triangle = [vertex(origin), vertex(middle), vertex(diagonal)] as const;
        const distanceAt = (fraction: number) => {
          const center = centerAt(fraction);
          return squaredDistance(center, closestPoint(center, triangle));
        };
        let fraction = 0;
        if (distanceAt(0) > radiusSquared) {
          let lower = 0;
          let upper = endFraction;
          for (let iteration = 0; iteration < 80; iteration++) {
            const left = (2 * lower + upper) / 3;
            const right = (lower + 2 * upper) / 3;
            if (distanceAt(left) <= distanceAt(right)) upper = right;
            else lower = left;
          }
          // Include the closed right endpoint explicitly for an isolated touch there.
          const interiorMinimum = (lower + upper) / 2;
          const minimum =
            distanceAt(endFraction) <= distanceAt(interiorMinimum) ? endFraction : interiorMinimum;
          const minimumDistance = distanceAt(minimum);
          if (minimumDistance > radiusSquared + 1e-13) continue;
          fraction = minimum;
          if (minimumDistance < radiusSquared - 1e-13) {
            lower = 0;
            upper = minimum;
            for (let iteration = 0; iteration < 60; iteration++) {
              const middleTime = (lower + upper) / 2;
              if (distanceAt(middleTime) <= radiusSquared) upper = middleTime;
              else lower = middleTime;
            }
            fraction = upper;
          }
        }
        if (earliest === undefined || fraction < earliest.fraction) {
          earliest = {fraction, point: closestPoint(centerAt(fraction), triangle)};
        }
      }
    }
  }
  return earliest;
}
