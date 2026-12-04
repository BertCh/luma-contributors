// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import gdalFixture from './urban-surface-gdal.json';

export const GRID: GPURasterMetadata = {
  width: 6,
  height: 4,
  affine: [1, 0, 10, 0, -1, 24],
  pixelInterpretation: 'area'
};

type Rectangle = readonly [left: number, bottom: number, right: number, top: number];
const FOOTPRINTS: readonly (readonly Rectangle[])[] = [
  [
    [10, 20, 14, 24],
    [11, 21, 13, 23]
  ],
  [[12, 22, 15, 24]],
  [[14, 20, 16, 22]],
  [[15, 22, 16, 24]],
  [[14, 20, 15, 22]]
];

// Each bit is a separate GDAL center burn so feature drawing order cannot choose the roof.
export const GDAL_CENTER_SUPPORT = gdalFixture.centerSupport;
export const GDAL_EDGE_SUPPORT = gdalFixture.exactCenterEdge;
export const EDGE_GRID: GPURasterMetadata = {
  width: 2,
  height: 1,
  affine: [1, 0, 0, 0, -1, 1],
  pixelInterpretation: 'area'
};
export const EDGE_ROOF: Rectangle = [0.5, 0, 1.5, 1];
export const PROJECTED_GRID: GPURasterMetadata = {
  width: 8,
  height: 1,
  affine: [0.25, 0, 10_000_000.4, 0, -1, 1],
  pixelInterpretation: 'area'
};
export const PROJECTED_ROOF: Rectangle = [10_000_001, 0, 10_000_002, 1];
export const PROJECTED_GDAL_SUPPORT = {
  world: gdalFixture.projectedWorldGrid,
  rounded: gdalFixture.projectedRoundedGrid
};

export function computeRectangleSupport(
  grid: GPURasterMetadata,
  [left, , right]: Rectangle
): number[] {
  return Array.from({length: grid.width}, (_, column) => {
    const center = grid.affine[2] + (column + 0.5) * grid.affine[0];
    return Number(left < center && center < right);
  });
}

export const ELEVATION = new Float32Array([
  100,
  101,
  102,
  103,
  104,
  105,
  110,
  111,
  112,
  113,
  114,
  115,
  // The last cell is below the vertical datum with no usable canopy or footprint height.
  120,
  121,
  122,
  123,
  124,
  -3,
  130,
  131,
  132,
  133,
  134,
  NaN
]);
export const ELEVATION_VALIDITY = new Uint32Array(24).fill(1);
ELEVATION_VALIDITY[8] = 0;

export const CANOPY_NODATA = 9999;
export const CANOPY_SCALE = 0.5;
export const CANOPY_RAW = new Int32Array([
  0,
  10,
  70,
  16,
  10,
  -8,
  4,
  14,
  6,
  36,
  22,
  0,
  18,
  0,
  8,
  CANOPY_NODATA,
  16,
  18,
  0,
  0,
  0,
  0,
  10,
  2
]);
export const CANOPY_VALIDITY = new Uint32Array(24).fill(2);
CANOPY_VALIDITY[17] = 0;

export const FOOTPRINT_MASK = new Uint32Array([1, 1, 1, 1, 0]);
export const RELATIVE_ROOFS = new Float32Array([9.25, 19.5, NaN, 0, 100]);
export const ABSOLUTE_ROOFS = new Float32Array([117.25, 136.5, NaN, 0, 200]);
export const MAXIMUM_FLOAT32 = (2 - 2 ** -23) * 2 ** 127;

/** Closed exterior rings and clockwise holes, with one polygon per GeoArrow feature. */
export function createFootprintGeometry(
  footprints: readonly (readonly Rectangle[])[] = FOOTPRINTS
) {
  const positions: number[] = [];
  const polygonOffsets = [0];
  const ringOffsets = [0];
  for (const rectangles of footprints) {
    for (const [ring, [left, bottom, right, top]] of rectangles.entries()) {
      if (ring === 0) {
        positions.push(left, bottom, right, bottom, right, top, left, top, left, bottom);
      } else {
        positions.push(left, bottom, left, top, right, top, right, bottom, left, bottom);
      }
      ringOffsets.push(positions.length / 2);
    }
    polygonOffsets.push(ringOffsets.length - 1);
  }
  return {
    positions: new Float32Array(positions),
    featureOffsets: Uint32Array.from(polygonOffsets, (_, index) => index),
    polygonOffsets: new Uint32Array(polygonOffsets),
    ringOffsets: new Uint32Array(ringOffsets)
  };
}

/** Independent direct center-in-rectangle test for the fixed GDAL support fixture. */
export function computeCenterSupport(): number[] {
  return GDAL_CENTER_SUPPORT.map((_, cell) => {
    const x = 10.5 + (cell % GRID.width);
    const y = 23.5 - Math.floor(cell / GRID.width);
    const inside = ([left, bottom, right, top]: Rectangle) =>
      x > left && x < right && y > bottom && y < top;
    return FOOTPRINTS.reduce(
      (bits, [shell, ...holes], feature) =>
        inside(shell) && !holes.some(inside) ? bits | (1 << feature) : bits,
      0
    );
  });
}

/** Uses binary64 additions and builds absolute candidate elevations individually per footprint. */
export function computeUrbanSurfaceReference(
  reference: 'ground' | 'absolute',
  roofs = reference === 'ground' ? RELATIVE_ROOFS : ABSOLUTE_ROOFS,
  includeCanopy = true,
  elevation = ELEVATION
) {
  const values: number[] = [];
  const burnValues: number[] = [];
  const burnValidity: number[] = [];
  for (const [cell, support] of GDAL_CENTER_SUPPORT.entries()) {
    const candidates = Array.from(roofs).filter(
      (value, feature) =>
        (support & (1 << feature)) !== 0 && FOOTPRINT_MASK[feature] !== 0 && Number.isFinite(value)
    );
    burnValues.push(candidates.length ? Math.max(...candidates) : 0);
    burnValidity.push(Number(candidates.length > 0));
    const ground = elevation[cell];
    const canopy = CANOPY_RAW[cell];
    const absolute = reference === 'absolute' ? candidates : [];
    const increments = reference === 'ground' ? [...candidates] : [];
    if (includeCanopy && CANOPY_VALIDITY[cell] && canopy !== CANOPY_NODATA) {
      increments.push(CANOPY_SCALE * canopy);
    }
    const surface = Math.max(ground, ...absolute, ...increments.map(height => ground + height));
    // Near the ceiling, a tiny positive term may disappear even in binary64.
    const increment = Math.max(0, ...increments);
    const room = MAXIMUM_FLOAT32 - Math.max(ground, increment);
    const exceedsRange =
      surface > MAXIMUM_FLOAT32 || (ground > 0 && Math.min(ground, increment) > room);
    values.push(
      ELEVATION_VALIDITY[cell] && Number.isFinite(ground) && !exceedsRange ? surface : NaN
    );
  }
  return {
    values,
    validity: values.map(value => Number(Number.isFinite(value))),
    burnValues,
    burnValidity
  };
}
