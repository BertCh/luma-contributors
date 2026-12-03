// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';

// Leave room for float32 projection, dot contraction, and the point-pixel shift.
const PROJECTION_ROUNDING_ALLOWANCE = 8 * 2 ** -23;
const MINIMUM_NORMAL_FLOAT32 = 2 ** -126;

function isNormalOrZero(value: number): boolean {
  return value === 0 || (Number.isFinite(value) && Math.abs(value) >= MINIMUM_NORMAL_FLOAT32);
}

function getPackedWorldOffset(position: number, origin: number): number {
  // Match the classifier's split origin and correctly rounded subtraction into one float32.
  const high = Math.fround(origin);
  const low = Math.fround(origin - high);
  const difference = (position - high) - low;
  const offset = Math.fround(difference);
  return [position, high, low, difference, offset].every(isNormalOrZero) ? offset : NaN;
}

function mapsToPixelAxis(
  firstTerm: number,
  secondTerm: number,
  shift: number,
  index: number,
  exactOrigins: boolean
): boolean {
  const magnitude = Math.abs(firstTerm) + Math.abs(secondTerm) + shift;
  if (!Number.isFinite(Math.fround(magnitude))) return false;
  const projected = firstTerm + secondTerm + shift;
  // One exact nonzero term and no shift can land exactly on an inclusive area boundary.
  if (
    exactOrigins &&
    shift === 0 &&
    (firstTerm === 0 || secondTerm === 0) &&
    projected === Math.fround(projected)
  ) {
    return Math.floor(projected) === index;
  }
  const allowance = PROJECTION_ROUNDING_ALLOWANCE * Math.max(1, magnitude);
  return projected - allowance >= index && projected + allowance < index + 1;
}

/** Returns the packed center only when the classifier's float32 inverse can identify the cell. */
export function getCheckedPixelEditPosition(
  grid: GPURasterMetadata,
  pixelId: number,
  center: readonly [number, number]
): readonly [number, number] | undefined {
  const packed = [Math.fround(center[0]), Math.fround(center[1])] as const;
  const [columnX, rowX, originX, columnY, rowY, originY] = grid.affine;
  const determinant = columnX * rowY - rowX * columnY;
  const offsetX = getPackedWorldOffset(packed[0], originX);
  const offsetY = getPackedWorldOffset(packed[1], originY);
  const shift = grid.pixelInterpretation === 'point' ? 0.5 : 0;
  const exactOrigins = originX === Math.fround(originX) && originY === Math.fround(originY);

  const columnMatches = mapsToPixelAxis(
    Math.fround(rowY / determinant) * offsetX,
    Math.fround(-rowX / determinant) * offsetY,
    shift,
    pixelId % grid.width,
    exactOrigins
  );
  const rowMatches = mapsToPixelAxis(
    Math.fround(-columnY / determinant) * offsetX,
    Math.fround(columnX / determinant) * offsetY,
    shift,
    Math.floor(pixelId / grid.width),
    exactOrigins
  );
  return columnMatches && rowMatches ? packed : undefined;
}
