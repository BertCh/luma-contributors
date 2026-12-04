// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUSpatialContext} from '../../../src/analysis-core/contracts/spatial-context';

export const CLOUD_ORIGIN = [500000.0625, 4650000.125, 128.25] as const;
export const ABSOLUTE_CROP_CONTEXT = {
  coordinateSpace: 'planar',
  metric: 'native',
  datum: 'EPSG:4326',
  frame: {id: 'crop-projected-crs', kind: 'crs', crs: 'EPSG:32633'}
} satisfies GPUSpatialContext;
export const GEOGRAPHIC_CROP_CONTEXT = {
  coordinateSpace: 'longitude-latitude',
  metric: 'none',
  edgeModel: 'linear',
  datum: 'EPSG:4326'
} satisfies GPUSpatialContext;

export function makeCloudSpatialContext(): GPUSpatialContext {
  return {
    coordinateSpace: 'planar',
    metric: 'native',
    units: 'meters',
    datum: 'EPSG:4326',
    frame: {
      id: 'coordinate-views-utm',
      kind: 'crs',
      crs: 'EPSG:32633',
      anchor: 'relative-origin',
      precision: 'float32-origin-relative',
      origin: [CLOUD_ORIGIN[0], CLOUD_ORIGIN[1]]
    }
  };
}

export function makeCloudFixture() {
  return {
    points: [
      [0.25, 0.75, 40],
      [2, 1, NaN], // Exact sloping edge; nearest sample is on an internal pixel boundary.
      [2.5, 2.5, 15], // In the raster and triangle bounds, but outside the triangle.
      [0, 3, 52], // Triangle vertex at the raster's upper-left corner.
      [1.5, 0.5, 22], // Masked, although the coordinates are usable.
      [Infinity, 1.5, 11], // Z is still usable when XY is not.
      [-0.25, 0.5, 27], // Outside both crop and raster.
      [3, 0, 80], // Triangle vertex at the raster's lower-right corner.
      [0.75, 1.25, -Infinity],
      [2.25, 1.75, 51], // Raster's masked cell.
      [0.125, 0.125, -0],
      [1, NaN, 11] // A finite X alone is insufficient for a 2D lookup.
    ] as [number, number, number][],
    mask: Uint32Array.of(5, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1),
    parentRows: Uint32Array.of(8, 2, 11, 14, 4, 6, 0, 13, 1, 10, 15, 3),
    parentIntensities: Uint32Array.of(
      63,
      25,
      72,
      90,
      30,
      200,
      82,
      300,
      91,
      400,
      39,
      85,
      500,
      56,
      47,
      12
    ),
    // CCW triangle, implicitly closed. Local to CLOUD_ORIGIN, as are the input points.
    polygon: Float32Array.of(0, 0, 3, 0, 0, 3),
    // Unit cells, rows run from y=3 southward. DEM values are absolute elevations.
    raster: Float32Array.of(130, 131, 132, 140, 141, 142, 150, 151, 152),
    rasterMask: Uint32Array.of(1, 1, 1, 1, 1, 0, 1, 1, 1)
  };
}

/** PDAL-style 2D crop for this specific closed triangle, using its three analytic half planes. */
export function cropCloudFixture(
  points: readonly (readonly number[])[],
  mask: Uint32Array,
  activeCount: number
) {
  const rows: number[] = [];
  points.slice(0, activeCount).forEach(([x, y], row) => {
    if (mask[row] && x >= 0 && y >= 0 && x + y <= 3) rows.push(row);
  });
  return rows;
}

/** Select the known 3x3 raster cell by interval comparisons, independently of shader indexing. */
function lookupCloudFixtureElevation(
  x: number,
  y: number,
  raster: Float32Array,
  rasterMask: Uint32Array
): number {
  if (!(x >= 0 && x <= 3 && y >= 0 && y <= 3)) return NaN;
  const column = x < 1 ? 0 : x < 2 ? 1 : 2;
  const row = y > 2 ? 0 : y > 1 ? 1 : 2;
  const cell = row * 3 + column;
  return rasterMask[cell] ? raster[cell] : NaN;
}

export function evaluateCloudFixture(
  fixture: ReturnType<typeof makeCloudFixture>,
  activeCount: number
) {
  const {points, mask, raster, rasterMask, parentRows, parentIntensities} = fixture;
  const rows = points.map(([x, y, elevation], row) => {
    const visible = row < activeCount && Boolean(mask[row]);
    const hasPosition = visible && Number.isFinite(x) && Number.isFinite(y);
    const hasElevation = visible && Number.isFinite(elevation);
    const sample = visible ? lookupCloudFixtureElevation(x, y, raster, rasterMask) : NaN;
    return {
      row,
      position: hasPosition ? [x, y] : [NaN, NaN],
      elevation: hasElevation ? elevation : NaN,
      validity: Number(hasPosition),
      elevationValidity: Number(hasElevation),
      sample,
      sampleValidity: Number(Number.isFinite(sample))
    };
  });
  const cropRows = cropCloudFixture(points, mask, activeCount);
  const croppedParentRows = cropRows.map(row => parentRows[row]);
  return {
    rows,
    cropRows,
    croppedParentRows,
    croppedIntensities: croppedParentRows.map(row => parentIntensities[row]),
    complete: Number(activeCount <= points.length)
  };
}
