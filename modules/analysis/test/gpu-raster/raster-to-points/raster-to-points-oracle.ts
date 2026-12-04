// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata, GPURasterScalarFormat} from '@luma.gl/graph/gpu-raster';

export type RasterToPointsOracleBand = {
  format: GPURasterScalarFormat;
  values: ArrayLike<number>;
  validity?: ArrayLike<number>;
  noDataValue?: number;
  scale?: number;
  offset?: number;
};

/** Enumerates coordinates in binary64 and models float32 band calibration separately. */
export function enumerateRasterPoints(
  grid: GPURasterMetadata,
  band: RasterToPointsOracleBand,
  capacity: number,
  localOrigin: readonly [number, number] = [0, 0]
) {
  const eligible: {sourceRow: number; position: [number, number]; value: number}[] = [];
  const shift = grid.pixelInterpretation === 'area' ? 0.5 : 0;
  const [columnX, rowX, originX, columnY, rowY, originY] = grid.affine;
  const {format, noDataValue} = band;
  const sentinel =
    format === 'float32' && noDataValue !== undefined ? Math.fround(noDataValue) : noDataValue;
  const scale = Math.fround(band.scale ?? 1);
  const offset = Math.fround(band.offset ?? 0);
  for (let row = 0; row < grid.height; row++) {
    for (let column = 0; column < grid.width; column++) {
      const sourceRow = row * grid.width + column;
      const stored = band.values[sourceRow];
      const raw = format === 'float32' ? Math.fround(stored) : stored;
      if (band.validity?.[sourceRow] === 0 || raw === sentinel || !Number.isFinite(raw)) {
        continue;
      }
      // Match native-to-f32 conversion and literal rounding. These fixtures have exact products
      // after conversion, so contraction of the multiply and add cannot change the expected values.
      const value = Math.fround(Math.fround(Math.fround(raw) * scale) + offset);
      if (!Number.isFinite(value)) continue;
      eligible.push({
        sourceRow,
        position: [
          originX - localOrigin[0] + (column + shift) * columnX + (row + shift) * rowX,
          originY - localOrigin[1] + (column + shift) * columnY + (row + shift) * rowY
        ],
        value
      });
    }
  }
  const live = eligible.slice(0, capacity);
  return {
    ids: live.map(point => point.sourceRow),
    positions: live.flatMap(point => point.position),
    values: live.map(point => point.value),
    status: {
      count: live.length,
      requiredCount: eligible.length,
      overflow: Number(eligible.length > capacity)
    }
  };
}

export const ROTATED_GRID: GPURasterMetadata = {
  width: 3,
  height: 2,
  affine: [2, 1, 100, 0.5, -3, 200],
  pixelInterpretation: 'area'
};

export const ROTATED_VALUES = [11, -9999, 15, 18, -9999, 22];

// Hand-evaluated gdal2xyz v3.11 -skipnodata XYZ rows for the synthetic values above.
// gdal2xyz always places points at half-integer GDAL pixel/line coordinates. The area
// geotransform is [100, 2, 1, 200, 0.5, -3]. For the point registration, a GDAL corner
// transform has translation [98.5, 201.25], so its first center is [100, 200] (RFC 33).
// https://github.com/OSGeo/gdal/blob/v3.11.0/swig/python/gdal-utils/osgeo_utils/gdal2xyz.py#L152-L188
// https://gdal.org/en/stable/development/rfc/rfc33_gtiff_pixelispoint.html
export const GDAL_XYZ = {
  area: [
    [101.5, 198.75, 11],
    [105.5, 199.75, 15],
    [102.5, 195.75, 18],
    [106.5, 196.75, 22]
  ],
  point: [
    [100, 200, 11],
    [104, 201, 15],
    [101, 197, 18],
    [105, 198, 22]
  ]
};
