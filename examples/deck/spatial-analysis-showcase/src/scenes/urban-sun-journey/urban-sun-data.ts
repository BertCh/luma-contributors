// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {UrbanSunStep} from '@luma-contributors/analysis/gpu-terrain';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';

export const URBAN_SUN_JOURNEY_ID = 'urban-sun-journey';
export const URBAN_SUN_DIFFUSE_IRRADIANCE = 80;
export const URBAN_SUN_GRID: GPURasterMetadata = {
  width: 18,
  height: 12,
  affine: [10, 0, 0, 0, -10, 120],
  pixelInterpretation: 'area'
};
export const URBAN_SUN_CELL_COUNT = URBAN_SUN_GRID.width * URBAN_SUN_GRID.height;

export type UrbanSunPosition = readonly [east: number, north: number];
export type UrbanSunBounds = readonly [west: number, south: number, east: number, north: number];
export type UrbanSunFixture = 'block' | 'flat';

// Idealized equatorial equinox directions at 08:00, 10:00, 14:00, 16:00 and 20:00 solar time.
// These are five weighted intervals, with gaps, sampled at their stated midpoints.
export const URBAN_SUN_STEPS: readonly UrbanSunStep[] = [
  {azimuthDegrees: 90, altitudeDegrees: 30, durationHours: 0.5, directNormalIrradiance: 1000},
  {azimuthDegrees: 90, altitudeDegrees: 60, durationHours: 1.25, directNormalIrradiance: 1000},
  {azimuthDegrees: 270, altitudeDegrees: 60, durationHours: 0.75, directNormalIrradiance: 1000},
  {azimuthDegrees: 270, altitudeDegrees: 30, durationHours: 0.25, directNormalIrradiance: 1000},
  {azimuthDegrees: 270, altitudeDegrees: -30, durationHours: 0.5, directNormalIrradiance: 0}
];

export const URBAN_SUN_ROOFS = [
  {id: 'workshop', name: 'West Workshop', bounds: [50, 60, 80, 80], heightMeters: 12},
  {id: 'hall', name: 'East Hall', bounds: [100, 40, 130, 90], heightMeters: 36}
] as const;

export const URBAN_SUN_STREETS = [
  {id: 'hall-walk', name: 'Hall Walk', start: [63, 55], end: [99, 55]},
  {id: 'garden-walk', name: 'Garden Walk', start: [112, 35], end: [129, 35]},
  {id: 'east-lane', name: 'East Lane', start: [157, 96], end: [167, 31]}
] as const;

export const URBAN_SUN_CANOPY_BOUNDS = [130, 20, 150, 40] as const;
const CANOPY_HEIGHT = 18;
const CANOPY_UNDER_HALL_CELL = 5 * URBAN_SUN_GRID.width + 11;

export function getUrbanSunCellBounds(cell: number): UrbanSunBounds {
  const [eastStep, , originEast, , northStep, originNorth] = URBAN_SUN_GRID.affine;
  const west = originEast + (cell % URBAN_SUN_GRID.width) * eastStep;
  const north = originNorth + Math.floor(cell / URBAN_SUN_GRID.width) * northStep;
  return [west, north + northStep, west + eastStep, north];
}

export function getUrbanSunRectangle([
  west,
  south,
  east,
  north
]: UrbanSunBounds): UrbanSunPosition[] {
  return [
    [west, south],
    [east, south],
    [east, north],
    [west, north],
    [west, south]
  ];
}

export function createUrbanSunInputs(fixture: UrbanSunFixture) {
  const elevations = new Float32Array(URBAN_SUN_CELL_COUNT);
  const canopy = new Float32Array(URBAN_SUN_CELL_COUNT);
  if (fixture === 'block') {
    const [canopyWest, canopySouth, canopyEast, canopyNorth] = URBAN_SUN_CANOPY_BOUNDS;
    for (let cell = 0; cell < canopy.length; cell++) {
      const [west, south, east, north] = getUrbanSunCellBounds(cell);
      if (
        west >= canopyWest &&
        east <= canopyEast &&
        south >= canopySouth &&
        north <= canopyNorth
      ) {
        canopy[cell] = CANOPY_HEIGHT;
      }
    }
    canopy[CANOPY_UNDER_HALL_CELL] = 8;
  }
  const rings = URBAN_SUN_ROOFS.map(roof => getUrbanSunRectangle(roof.bounds));
  const polygonOffsets = Uint32Array.of(0, 1, 2);
  return {
    elevations,
    canopy,
    heights: Float32Array.from(URBAN_SUN_ROOFS, roof =>
      fixture === 'block' ? roof.heightMeters : 0
    ),
    positions: Float32Array.from(rings.flatMap(ring => ring.flat())),
    featureOffsets: polygonOffsets,
    polygonOffsets,
    ringOffsets: Uint32Array.of(0, rings[0].length, rings[0].length + rings[1].length)
  };
}
