// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata, GPURasterPixelBounds} from '@luma.gl/graph/gpu-raster';
import type {GPURasterWindowProps} from '../../../src/raster-analysis/raster-window/index';
import {planRasterWindows} from '../../../src/raster-analysis/raster-window-planning/index';
import type {RasterWindowExecutionOutput} from '../../../src/raster-analysis/windowed-execution/index';

export const NODATA = 0xffffffff;
export const INTEGER_EDGES = [2, 4, 16_777_216, 16_777_217, 0xfffffffe];
export const INTEGER_GRID: GPURasterMetadata = {
  width: 7,
  height: 5,
  affine: [2, 1, 100, -1, -3, 200],
  pixelInterpretation: 'area'
};
export const INTEGER_VALUES = Uint32Array.of(
  1,
  2,
  3,
  4,
  16_777_216,
  16_777_217,
  0xfffffffe,
  2,
  NODATA,
  2,
  0,
  13,
  16_777_217,
  8,
  8,
  9,
  2,
  3,
  NODATA,
  16_777_216,
  16_777_217,
  4,
  5,
  6,
  7,
  8,
  9,
  10,
  2,
  2,
  2,
  21,
  3,
  4,
  NODATA
);
// An interior cell is masked independently of the nodata sentinel.
export const INTEGER_VALIDITY = new Uint8Array(INTEGER_VALUES.length).fill(1);
INTEGER_VALIDITY[1] = 0;

export function makeWindowPlan(
  grid: GPURasterMetadata,
  concurrentSlots: number,
  coreWidth: number,
  coreHeight: number
) {
  return planRasterWindows({
    grid,
    halo: [2, 1],
    maximumByteLength: 64 * 1024,
    concurrentSlots,
    maximumCoreWidth: coreWidth,
    maximumCoreHeight: coreHeight,
    input: {bandByteWidths: [4], validity: 'per-band'},
    scratch: {bytesPerClippedInputCell: 16, bytesPerCoreCell: 40, fixedByteLength: 1024}
  });
}

export function makeOutput(binCount: number): RasterWindowExecutionOutput {
  return {
    sum: Float64Array.of(-123),
    minimum: Float64Array.of(-123),
    maximum: Float64Array.of(-123),
    validCount: Float64Array.of(-123),
    histogram: new Float64Array(binCount).fill(-123),
    status: {complete: Uint32Array.of(1)}
  };
}

export function decodeFixtureWindow(
  grid: GPURasterMetadata,
  [left, top, right, bottom]: GPURasterPixelBounds,
  values: Uint32Array | Int32Array | Float32Array,
  validity?: Uint8Array
): GPURasterWindowProps['raster'] {
  const width = right - left;
  const height = bottom - top;
  const sourceRows = Array.from({length: height}, (_, row) => (top + row) * grid.width + left);
  const data = values.slice(0, width * height);
  const mask = validity?.slice(0, width * height);
  for (const [row, sourceIndex] of sourceRows.entries()) {
    data.set(values.subarray(sourceIndex, sourceIndex + width), row * width);
    if (validity) mask?.set(validity.subarray(sourceIndex, sourceIndex + width), row * width);
  }
  const [columnX, rowX, originX, columnY, rowY, originY] = grid.affine;
  const dtype =
    data instanceof Uint32Array ? 'uint32' : data instanceof Int32Array ? 'int32' : 'float32';
  return {
    width,
    height,
    bandCount: 1,
    data,
    dtype,
    transform: [
      columnX,
      rowX,
      originX + columnX * left + rowX * top,
      columnY,
      rowY,
      originY + columnY * left + rowY * top
    ],
    pixelRegistration: grid.pixelInterpretation,
    noData: dtype === 'uint32' ? NODATA : undefined,
    validityMasks: mask ? [{data: mask, width, height}] : undefined
  };
}

/** Resident oracle. Filters the entire array once, then independently counts each bin. */
export function computeResidentReference(
  values: Uint32Array | Int32Array | Float32Array,
  edges: readonly number[],
  validity?: Uint8Array
) {
  const valid = Array.from(values).filter(
    (value, index) =>
      (!validity || validity[index] !== 0) &&
      (values instanceof Uint32Array ? value !== NODATA : Number.isFinite(value))
  );
  const sum =
    values instanceof Float32Array
      ? valid.reduce((total, value) => total + value, 0)
      : valid.reduce((total, value) => total + BigInt(value), 0n);
  return {
    sum,
    validCount: valid.length,
    minimum: valid.length === 0 ? NaN : Math.min(...valid),
    maximum: valid.length === 0 ? NaN : Math.max(...valid),
    histogram: edges
      .slice(1)
      .map(
        (upper, index) =>
          valid.filter(
            value =>
              value >= edges[index] && (index === edges.length - 2 ? value <= upper : value < upper)
          ).length
      )
  };
}
