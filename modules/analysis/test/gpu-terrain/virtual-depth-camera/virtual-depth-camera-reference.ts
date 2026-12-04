// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  getPhilox4x32,
  getPhiloxOpenUnitFloat,
  getPhiloxUnitFloat,
  PHILOX_PURPOSES
} from '../../../src/analysis-core/kernels/philox-random';
import type {GPUVirtualDepthCameraSettings} from '../../../src/gpu-terrain/virtual-depth-camera/index';

type Vector = readonly [number, number, number];
type Facet = readonly [Vector, Vector, Vector];

export type VirtualDepthReferencePixel = {depth: number; incidenceAngle: number; validity: number};

export function makeVirtualDepthCameraSettings(
  grid: GPURasterMetadata,
  overrides: Partial<GPUVirtualDepthCameraSettings> = {}
): GPUVirtualDepthCameraSettings {
  return {
    grid,
    cameraPosition: [0.5, 0.5, 10],
    cameraForward: [0, 0, -1],
    cameraUp: [0, 1, 0],
    principalPoint: [0.5, 0.5],
    focalLength: [4, 4],
    maximumDepth: 100,
    ...overrides
  };
}

function dot(first: Vector, second: Vector): number {
  return first[0] * second[0] + first[1] * second[1] + first[2] * second[2];
}

function cross(first: Vector, second: Vector): Vector {
  return [
    first[1] * second[2] - first[2] * second[1],
    first[2] * second[0] - first[0] * second[2],
    first[0] * second[1] - first[1] * second[0]
  ];
}

function subtract(first: Vector, second: Vector): Vector {
  return [first[0] - second[0], first[1] - second[1], first[2] - second[2]];
}

function normalize(vector: Vector): Vector {
  const length = Math.hypot(...vector);
  return [vector[0] / length, vector[1] / length, vector[2] / length];
}

function intersectFacet(direction: Vector, [first, second, third]: Facet) {
  const firstEdge = subtract(second, first);
  const secondEdge = subtract(third, first);
  const directionCross = cross(direction, secondEdge);
  const determinant = dot(firstEdge, directionCross);
  if (determinant === 0) return undefined;
  const offset = subtract([0, 0, 0], first);
  const secondWeight = dot(offset, directionCross) / determinant;
  const offsetCross = cross(offset, firstEdge);
  const thirdWeight = dot(direction, offsetCross) / determinant;
  // Float64 barycentric slack permits exact shared edges after rounding the dot products.
  if (secondWeight < -1e-12 || thirdWeight < -1e-12 || secondWeight + thirdWeight > 1 + 1e-12) {
    return undefined;
  }
  return {
    depth: dot(secondEdge, offsetCross) / determinant,
    normal: normalize(cross(firstEdge, secondEdge))
  };
}

const MISSING_PIXEL: VirtualDepthReferencePixel = {depth: NaN, incidenceAngle: NaN, validity: 0};
// This is the documented per-band and combined elevation limit in native units.
const MAXIMUM_SURFACE_HEIGHT = 10_000_000;

/**
 * Exhaustive float64 oracle. Builds triangles in camera-relative world coordinates and uses
 * Möller–Trumbore barycentric intersections. The GPU uses a grid-space DDA and plane equations.
 * Inputs are calibrated. Missing and out-of-range samples are holes. Apply the surface's
 * float32 representation before intersecting in float64. Use cases with unique nearest
 * surfaces or matching normals at tied depths. The oracle has no traversal budget.
 */
export function computeVirtualDepthCameraReference(
  settings: GPUVirtualDepthCameraSettings,
  imageWidth: number,
  imageHeight: number,
  elevation: readonly number[],
  buildingHeights?: readonly number[]
): VirtualDepthReferencePixel[] {
  const {grid, cameraPosition, focalLength, principalPoint} = settings;
  const {
    minimumDepth = Math.fround(0.0001),
    maximumDepth,
    depthSigmaIntercept = 0,
    depthSigmaSlope = 0,
    depthResolution = 0,
    incidenceDropout = 0,
    seed = 0
  } = settings;
  const representedResolution = Math.fround(depthResolution);
  const [columnX, rowX, originX, columnY, rowY, originY] = grid.affine;
  const shift = grid.pixelInterpretation === 'area' ? 0.5 : 0;
  const vertices = elevation.map((height, index): Vector => {
    const column = (index % grid.width) + shift;
    const row = Math.floor(index / grid.width) + shift;
    const terrain = Math.fround(height);
    const building = buildingHeights ? Math.fround(buildingHeights[index]) : 0;
    const combined = Math.fround(terrain + building);
    const usable =
      Math.abs(terrain) <= MAXIMUM_SURFACE_HEIGHT &&
      building >= 0 &&
      building <= MAXIMUM_SURFACE_HEIGHT &&
      Math.abs(combined) <= MAXIMUM_SURFACE_HEIGHT;
    return [
      originX - cameraPosition[0] + columnX * column + rowX * row,
      originY - cameraPosition[1] + columnY * column + rowY * row,
      usable ? combined - cameraPosition[2] : NaN
    ];
  });
  const facets: Facet[] = [];
  for (let row = 0; row < grid.height - 1; row++) {
    for (let column = 0; column < grid.width - 1; column++) {
      const corner = row * grid.width + column;
      const diagonal = vertices[corner + grid.width + 1];
      const possible: Facet[] = [
        [vertices[corner], vertices[corner + 1], diagonal],
        [vertices[corner], diagonal, vertices[corner + grid.width]]
      ];
      facets.push(...possible.filter(facet => facet.every(vertex => Number.isFinite(vertex[2]))));
    }
  }

  const forward = normalize(settings.cameraForward);
  const right = normalize(cross(forward, settings.cameraUp));
  const down = cross(forward, right);
  return Array.from({length: imageWidth * imageHeight}, (_, pixel) => {
    const horizontal = ((pixel % imageWidth) + 0.5 - principalPoint[0]) / focalLength[0];
    const vertical = (Math.floor(pixel / imageWidth) + 0.5 - principalPoint[1]) / focalLength[1];
    const direction: Vector = [
      forward[0] + horizontal * right[0] + vertical * down[0],
      forward[1] + horizontal * right[1] + vertical * down[1],
      forward[2] + horizontal * right[2] + vertical * down[2]
    ];
    let nearest: ReturnType<typeof intersectFacet>;
    for (const facet of facets) {
      const hit = intersectFacet(direction, facet);
      if (
        hit &&
        hit.depth >= minimumDepth &&
        hit.depth <= maximumDepth &&
        (!nearest || hit.depth < nearest.depth)
      )
        nearest = hit;
    }
    if (!nearest) return MISSING_PIXEL;

    const cosine = Math.min(1, Math.abs(dot(normalize(direction), nearest.normal)));
    const [radius, azimuth, dropout] = getPhilox4x32(
      [pixel, 0, 2, 0],
      [seed, PHILOX_PURPOSES.splatSimulateLiDAR.id]
    );
    if (getPhiloxUnitFloat(dropout) < incidenceDropout * (1 - cosine)) return MISSING_PIXEL;
    const gaussian =
      Math.sqrt(-2 * Math.log(getPhiloxOpenUnitFloat(radius))) *
      Math.cos(2 * Math.PI * getPhiloxOpenUnitFloat(azimuth));
    let depth = nearest.depth + (depthSigmaIntercept + depthSigmaSlope * nearest.depth) * gaussian;
    if (representedResolution > 0) {
      const nearestBin = Math.round(Math.fround(depth) / representedResolution);
      depth = Math.fround(nearestBin * representedResolution);
    }
    if (depth < minimumDepth || depth > maximumDepth) return MISSING_PIXEL;
    return {depth, incidenceAngle: Math.acos(cosine), validity: 1};
  });
}
