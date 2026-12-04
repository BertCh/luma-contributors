// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterBufferBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  validateFiniteNumber,
  validateRequirement
} from '../../../analysis-core/kernels/gpu-contributor-utils';

/** Maximum row or column offset per outlet, keeping the per-invocation search bounded. */
export const GPU_TERRAIN_POUR_POINT_SNAP_MAXIMUM_PIXEL_RADIUS = 32;

const MINIMUM_AFFINE_SCALE = 2 ** -110;
const MAXIMUM_GROUND_DISTANCE = 2 ** 127;
const MINIMUM_NORMALIZED_DETERMINANT = 1 / 256;
const MAXIMUM_FLOAT32 = 2 ** 128 - 2 ** 104;
const MINIMUM_FINITE_FLOAT32_KEY = 0x00800000;
const MAXIMUM_FINITE_FLOAT32_KEY = 0xff7fffff;
// A finite binary64 number is an integer in units of 2^-1074.
const BINARY64_ONE = 1n << 1074n;
const BINARY64_FRACTION_MASK = (1n << 52n) - 1n;

export const POUR_POINT_SNAP_PARAMETER = {
  minimumRankedKey: 0,
  maximumRankedKey: 1,
  rankInversion: 2,
  scoreMask: 3,
  noDataKey: 4,
  firstOffset: 5
} as const;
export const POUR_POINT_SNAP_WORDS_PER_OFFSET = 2;

/** Packs calibration bounds and a distance-ordered list of the eligible affine offsets. @internal */
export function getGPUTerrainPourPointSnapParameterValues(
  id: string,
  grid: GPURasterMetadata,
  searchDistance: number,
  accumulation: GPURasterBufferBand<'float32'>
) {
  validateRequirement(
    id,
    Number.isFinite(searchDistance) &&
      searchDistance >= 0 &&
      searchDistance <= MAXIMUM_GROUND_DISTANCE,
    `searchDistance must be a finite number in [0, ${MAXIMUM_GROUND_DISTANCE}]`
  );
  const {scale = 1, offset = 0, noDataValue} = accumulation;
  validateFiniteNumber(id, 'accumulation.scale', scale);
  validateFiniteNumber(id, 'accumulation.offset', offset);
  validateRequirement(
    id,
    noDataValue === undefined || typeof noDataValue === 'number',
    'accumulation.noDataValue must be a number when supplied'
  );
  if (noDataValue !== undefined && !Number.isNaN(noDataValue)) {
    validateFiniteNumber(id, 'accumulation.noDataValue', noDataValue);
  }

  const [columnToX, rowToX, , columnToY, rowToY] = grid.affine;
  const largestCoefficient = Math.max(
    Math.abs(columnToX),
    Math.abs(rowToX),
    Math.abs(columnToY),
    Math.abs(rowToY)
  );
  validateRequirement(
    id,
    largestCoefficient >= MINIMUM_AFFINE_SCALE && largestCoefficient <= MAXIMUM_GROUND_DISTANCE,
    `grid.affine largest linear coefficient magnitude must be in [${MINIMUM_AFFINE_SCALE}, ${MAXIMUM_GROUND_DISTANCE}]`
  );
  const scratch = new DataView(new ArrayBuffer(Float64Array.BYTES_PER_ELEMENT));
  const columnToXUnits = getBinary64Units(scratch, columnToX);
  const rowToXUnits = getBinary64Units(scratch, rowToX);
  const columnToYUnits = getBinary64Units(scratch, columnToY);
  const rowToYUnits = getBinary64Units(scratch, rowToY);
  const determinant = columnToXUnits * rowToYUnits - rowToXUnits * columnToYUnits;
  const determinantSquared = determinant ** 2n;
  const basisScale = 2 ** Math.floor(Math.log2(largestCoefficient));
  const minimumDeterminant =
    getBinary64Units(scratch, basisScale * Math.sqrt(MINIMUM_NORMALIZED_DETERMINANT)) ** 2n;
  validateRequirement(
    id,
    determinantSquared >= minimumDeterminant ** 2n,
    `grid.affine normalized determinant magnitude must be at least ${MINIMUM_NORMALIZED_DETERMINANT}`
  );

  // The inverse image of the ground disk is an ellipse. Its reach on each pixel axis is the
  // radius times the norm of the corresponding row of the inverse basis. Compare squares so
  // both the window bounds and the membership checks use the exact binary64 input values.
  const radiusSquared = getBinary64Units(scratch, searchDistance) ** 2n;
  const columnRadius = getPixelRadius(
    id,
    'column',
    grid.width - 1,
    determinantSquared,
    radiusSquared * (rowToYUnits ** 2n + rowToXUnits ** 2n)
  );
  const rowRadius = getPixelRadius(
    id,
    'row',
    grid.height - 1,
    determinantSquared,
    radiusSquared * (columnToYUnits ** 2n + columnToXUnits ** 2n)
  );
  const offsets: {column: number; row: number; squaredDistance: bigint}[] = [];
  for (let row = -rowRadius; row <= rowRadius; row++) {
    const rowX = rowToXUnits * BigInt(row);
    const rowY = rowToYUnits * BigInt(row);
    for (let column = -columnRadius; column <= columnRadius; column++) {
      const displacementX = columnToXUnits * BigInt(column) + rowX;
      const displacementY = columnToYUnits * BigInt(column) + rowY;
      const squaredDistance = displacementX ** 2n + displacementY ** 2n;
      if (squaredDistance <= radiusSquared) offsets.push({column, row, squaredDistance});
    }
  }
  offsets.sort((first, second) => {
    if (first.squaredDistance < second.squaredDistance) return -1;
    if (first.squaredDistance > second.squaredDistance) return 1;
    return first.row - second.row || first.column - second.column;
  });

  const values = new Uint32Array(
    POUR_POINT_SNAP_PARAMETER.firstOffset + offsets.length * POUR_POINT_SNAP_WORDS_PER_OFFSET
  );
  const packedScale = Math.fround(scale);
  const calibration = getCalibrationKeys(scratch, packedScale, Math.fround(offset));
  values[POUR_POINT_SNAP_PARAMETER.minimumRankedKey] = calibration.minimumRankedKey;
  values[POUR_POINT_SNAP_PARAMETER.maximumRankedKey] = calibration.maximumRankedKey;
  values[POUR_POINT_SNAP_PARAMETER.rankInversion] = calibration.rankInversion;
  values[POUR_POINT_SNAP_PARAMETER.scoreMask] = packedScale === 0 ? 0 : 0xffffffff;
  values[POUR_POINT_SNAP_PARAMETER.noDataKey] =
    noDataValue === undefined || Number.isNaN(noDataValue)
      ? 0xffffffff
      : getRawKey(scratch, noDataValue);
  const floats = new Float32Array(values.buffer);
  for (const [index, {column, row}] of offsets.entries()) {
    const word = POUR_POINT_SNAP_PARAMETER.firstOffset + index * POUR_POINT_SNAP_WORDS_PER_OFFSET;
    values[word] =
      ((row + GPU_TERRAIN_POUR_POINT_SNAP_MAXIMUM_PIXEL_RADIUS) << 8) |
      (column + GPU_TERRAIN_POUR_POINT_SNAP_MAXIMUM_PIXEL_RADIUS);
    floats[word + 1] = Math.hypot(
      columnToX * column + rowToX * row,
      columnToY * column + rowToY * row
    );
  }
  return {values, offsetCount: offsets.length};
}

function getPixelRadius(
  id: string,
  axis: 'column' | 'row',
  tileReach: number,
  determinantSquared: bigint,
  inverseNumeratorSquared: bigint
): number {
  const maximumRadius = GPU_TERRAIN_POUR_POINT_SNAP_MAXIMUM_PIXEL_RADIUS;
  validateRequirement(
    id,
    tileReach <= maximumRadius ||
      BigInt(maximumRadius + 1) ** 2n * determinantSquared > inverseNumeratorSquared,
    `searchDistance ${axis} radius in pixels must be at most ${maximumRadius}`
  );
  let radius = Math.min(tileReach, maximumRadius);
  while (BigInt(radius) ** 2n * determinantSquared > inverseNumeratorSquared) radius--;
  return radius;
}

/** Returns the exact signed coefficient of 2^-1074 for a finite JavaScript number. */
function getBinary64Units(scratch: DataView, value: number): bigint {
  scratch.setFloat64(0, value);
  const bits = scratch.getBigUint64(0);
  const exponent = (bits >> 52n) & 0x7ffn;
  const fraction = bits & BINARY64_FRACTION_MASK;
  const magnitude = exponent === 0n ? fraction : ((1n << 52n) | fraction) << (exponent - 1n);
  return bits >> 63n ? -magnitude : magnitude;
}

function getRawKey(scratch: DataView, value: number): number {
  scratch.setFloat32(0, value);
  const bits = scratch.getUint32(0);
  if ((bits & 0x7fffffff) === 0) return 0x80000000;
  return (bits ^ (bits >= 0x80000000 ? 0xffffffff : 0x80000000)) >>> 0;
}

/** Computes an inclusive interval in calibrated rank order, using finite float32 samples only. */
function getCalibrationKeys(scratch: DataView, scale: number, offset: number) {
  const rankInversion = scale < 0 ? 0xffffffff : 0;
  // In product units of 2^-2148 the affine value is an integer for every finite float32 sample.
  const scaleUnits = getBinary64Units(scratch, scale);
  const offsetUnits = getBinary64Units(scratch, offset) * BINARY64_ONE;
  const maximumScore = getBinary64Units(scratch, MAXIMUM_FLOAT32) * BINARY64_ONE;
  const findBound = (strict: boolean, score: bigint) => {
    let first = MINIMUM_FINITE_FLOAT32_KEY;
    let end = MAXIMUM_FINITE_FLOAT32_KEY + 1;
    while (first < end) {
      const middle = Math.floor((first + end) / 2);
      const rawKey = (middle ^ rankInversion) >>> 0;
      scratch.setUint32(0, rawKey ^ (rawKey >= 0x80000000 ? 0x80000000 : 0xffffffff));
      const calibrated =
        getBinary64Units(scratch, scratch.getFloat32(0)) * scaleUnits + offsetUnits;
      if (strict ? calibrated > score : calibrated >= score) {
        end = middle;
      } else {
        first = middle + 1;
      }
    }
    return first;
  };
  return {
    rankInversion,
    minimumRankedKey: findBound(false, 0n),
    maximumRankedKey: findBound(true, maximumScore) - 1
  };
}
