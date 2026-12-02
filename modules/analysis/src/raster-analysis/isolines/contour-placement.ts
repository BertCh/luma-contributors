// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {readRasterParameterOrigin} from '../raster-band-utils';

/** Size of the shared affine suffix in both contour parameter layouts. @internal */
export const CONTOUR_PLACEMENT_LENGTH = 10;

// Keep anchors exactly representable in float32 and their differences safe in WGSL i32.
const MAXIMUM_SAMPLE_ANCHOR = 0x40000000;

/** Validates the geometry axes and returns their orientation before and after packing. @internal */
export function getContourDeterminants(label: string, grid: GPURasterMetadata) {
  validateRequirement(
    label,
    grid.affine.length === 6 && grid.affine.every(Number.isFinite),
    'grid.affine must contain six finite values'
  );
  const [columnX, rowX, , columnY, rowY] = grid.affine;
  const packedAxes = [columnX, rowX, columnY, rowY].map(Math.fround);
  validateRequirement(
    label,
    packedAxes.every(Number.isFinite),
    'grid.affine axes must be finite in float32'
  );
  const [packedColumnX, packedRowX, packedColumnY, packedRowY] = packedAxes;
  // The products of the packed axes fit exactly in binary64. Determine winding from those
  // coefficients without rounding the determinant itself to float32.
  const packedDeterminant = packedColumnX * packedRowY - packedRowX * packedColumnY;
  const determinant = columnX * rowY - rowX * columnY;
  validateRequirement(
    label,
    determinant !== 0 && packedDeterminant !== 0,
    'grid.affine must be invertible before and after float32 conversion (nonzero determinant)'
  );
  validateRequirement(
    label,
    Math.sign(determinant) === Math.sign(packedDeterminant),
    'grid.affine determinant must keep its sign after float32 conversion'
  );
  return {determinant, packedDeterminant};
}

/**
 * Packs [anchorX, anchorY, columnX, rowX, columnY, rowY, columnAnchor, rowAnchor,
 * sampleShift, reflected]. The anchor is an integer sample index near localOrigin. Its world
 * coordinates exclude the area-pixel shift and are relative to localOrigin, computed in float64.
 * @internal
 */
export function writeContourPlacement(
  label: string,
  target: Float32Array,
  offset: number,
  grid: GPURasterMetadata,
  localOrigin: readonly [number, number] | undefined
): void {
  const [columnX, rowX, translationX, columnY, rowY, translationY] = grid.affine;
  const {determinant, packedDeterminant} = getContourDeterminants(label, grid);
  const [originX, originY] = readRasterParameterOrigin(label, localOrigin);
  const relativeX = translationX - originX;
  const relativeY = translationY - originY;
  const sampleShift = grid.pixelInterpretation === 'area' ? 0.5 : 0;
  const columnAnchor = localOrigin
    ? getSampleAnchor((rowX * relativeY - rowY * relativeX) / determinant, grid.width)
    : 0;
  const rowAnchor = localOrigin
    ? getSampleAnchor((columnY * relativeX - columnX * relativeY) / determinant, grid.height)
    : 0;
  const anchorX = Math.fround(relativeX + columnAnchor * columnX + rowAnchor * rowX);
  const anchorY = Math.fround(relativeY + columnAnchor * columnY + rowAnchor * rowY);
  validateRequirement(
    label,
    Number.isFinite(anchorX) && Number.isFinite(anchorY),
    'grid.affine sample anchor relative to localOrigin must be finite in float32'
  );
  target[offset] = anchorX;
  target[offset + 1] = anchorY;
  target[offset + 2] = columnX;
  target[offset + 3] = rowX;
  target[offset + 4] = columnY;
  target[offset + 5] = rowY;
  target[offset + 6] = columnAnchor;
  target[offset + 7] = rowAnchor;
  target[offset + 8] = sampleShift;
  target[offset + 9] = Number(packedDeterminant < 0);
}

function getSampleAnchor(index: number, sampleCount: number): number {
  return Math.fround(
    Math.round(Math.max(0, Math.min(sampleCount - 1, MAXIMUM_SAMPLE_ANCHOR, index)))
  );
}

/** Maps anchor-relative sample coordinates and exposes the orientation in the params binding. @internal */
export function getContourPlacementWGSL(offset: number): string {
  return /* wgsl */ `
fn getContourColumnAnchor() -> i32 {
  return i32(params[paramsOffset + ${offset + 6}u]);
}

fn getContourRowAnchor() -> i32 {
  return i32(params[paramsOffset + ${offset + 7}u]);
}

fn isContourReflected() -> bool {
  return params[paramsOffset + ${offset + 9}u] != 0.0;
}

fn getWorldPosition(column: f32, row: f32) -> vec2<f32> {
  let sampleShift = params[paramsOffset + ${offset + 8}u];
  let shiftedColumn = column + sampleShift;
  let shiftedRow = row + sampleShift;
  let x = params[paramsOffset + ${offset}u] +
    shiftedColumn * params[paramsOffset + ${offset + 2}u] +
    shiftedRow * params[paramsOffset + ${offset + 3}u];
  let y = params[paramsOffset + ${offset + 1}u] +
    shiftedRow * params[paramsOffset + ${offset + 5}u] +
    shiftedColumn * params[paramsOffset + ${offset + 4}u];
  return vec2<f32>(x, y);
}`;
}
