// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {validateRequirement} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {IS_FINITE_VALUE_WGSL} from '../../../analysis-core/kernels/wgsl-common';
import {MAXIMUM_MPPI_STEP_PIXELS} from './mppi-controller-parameters';

/** Bounds the inverse's float32 packing error using its residual against the supplied affine. */
export function getMPPIAffineError(
  id: string,
  affine: GPURasterMetadata['affine'],
  inverse: Float32Array
): number {
  const [columnX, rowX, , columnY, rowY] = affine;
  const residual = (first: number, second: number, expected: number) => {
    const magnitude = Math.abs(first) + Math.abs(second) + expected;
    // This budget includes host rounding in both products, the sum and subtraction.
    return Math.abs(first + second - expected) + 2 ** -48 * magnitude;
  };
  const residualNorm = Math.max(
    residual(inverse[0] * columnX, inverse[1] * columnY, 1) +
      residual(inverse[0] * rowX, inverse[1] * rowY, 0),
    residual(inverse[2] * columnX, inverse[3] * columnY, 0) +
      residual(inverse[2] * rowX, inverse[3] * rowY, 1)
  );
  validateRequirement(
    id,
    residualNorm <= 0.25,
    'grid.affine must have an inverse with a float32 packing residual norm at most 0.25'
  );
  // q = B*w = (I + residual)*p. Thus |p - q| <= residualNorm/(1-residualNorm) * |q|.
  return (residualNorm / (1 - residualNorm)) * (1 + 2 ** -20);
}

export const MPPI_SWEEP_DECLARATIONS = /* wgsl */ `
${IS_FINITE_VALUE_WGSL}

override GRID_WIDTH: u32;
override GRID_HEIGHT: u32;
const MAXIMUM_STEP_PIXELS = ${MAXIMUM_MPPI_STEP_PIXELS}.0;
// Uncertainty is capped at 1/8 pixel per endpoint. A closed interval narrower than
// five pixels (four plus two uncertainty margins and local rounding) touches at most six cells.
const MAXIMUM_PIXEL_ERROR = 0.125;
const MAXIMUM_SWEEP_AXIS_CELLS = ${MAXIMUM_MPPI_STEP_PIXELS + 2}i;
// 16 unit roundoffs cover the short products and sums in float32. The absolute
// floor also covers optional flush-to-zero of subnormals.
const RELATIVE_ROUNDING = ${2 ** -20};
const MINIMUM_ROUNDING = ${2 ** -120};

struct PixelOffset {
  position: vec2<f32>,
  error: vec2<f32>,
}

fn isFinitePosition(position: vec2<f32>) -> bool {
  return isFiniteValue(position.x) && isFiniteValue(position.y);
}

fn getWorldRounding(value: vec2<f32>) -> vec2<f32> {
  return abs(value) * RELATIVE_ROUNDING + vec2<f32>(MINIMUM_ROUNDING);
}

fn isSignedAxis(coefficients: vec2<f32>) -> bool {
  let absolute = abs(coefficients);
  return (absolute.x == 1.0 && absolute.y == 0.0) ||
    (absolute.x == 0.0 && absolute.y == 1.0);
}

fn getPixelOffset(world: vec2<f32>, worldError: vec2<f32>) -> PixelOffset {
  let column = vec2<f32>(model[modelOffset], model[modelOffset + 1u]);
  let row = vec2<f32>(model[modelOffset + 2u], model[modelOffset + 3u]);
  let columnTerms = column * world;
  let rowTerms = row * world;
  let position = vec2<f32>(columnTerms.x + columnTerms.y, rowTerms.x + rowTerms.y);
  let magnitudes = vec2<f32>(
    abs(columnTerms.x) + abs(columnTerms.y), abs(rowTerms.x) + abs(rowTerms.y)
  );
  // A signed identity row neither rounds a product nor combines two nonzero terms.
  let arithmeticError = select(
    magnitudes * RELATIVE_ROUNDING + vec2<f32>(MINIMUM_ROUNDING),
    vec2<f32>(0.0), vec2<bool>(isSignedAxis(column), isSignedAxis(row))
  );
  let transformedInputError = vec2<f32>(dot(abs(column), worldError), dot(abs(row), worldError));
  let roundingError = arithmeticError + transformedInputError;
  let magnitudeBound = abs(position) + roundingError;
  let inverseError = model[modelOffset + 11u] * max(magnitudeBound.x, magnitudeBound.y);
  return PixelOffset(position, (roundingError + vec2<f32>(inverseError + MINIMUM_ROUNDING)) *
    (1.0 + RELATIVE_ROUNDING));
}

fn isBoundedPixelOffset(pixel: PixelOffset) -> bool {
  return isFinitePosition(pixel.position) && isFinitePosition(pixel.error) &&
    all(pixel.error <= vec2<f32>(MAXIMUM_PIXEL_ERROR));
}

fn isInsideGrid(anchor: vec2<i32>, pixel: PixelOffset) -> bool {
  if (!isBoundedPixelOffset(pixel)) { return false; }
  let extent = vec2<i32>(i32(GRID_WIDTH), i32(GRID_HEIGHT));
  let padding = pixel.error + vec2<f32>(RELATIVE_ROUNDING);
  return all(pixel.position - padding >= vec2<f32>(-anchor)) &&
    all(pixel.position + padding < vec2<f32>(extent - anchor));
}

// The candidate box already overlaps the segment on both coordinate axes.
// Test the remaining separating axis, perpendicular to the segment, against
// a cell enlarged in both coordinates to include the endpoint uncertainty.
fn mayTouchCell(
  first: vec2<f32>, second: vec2<f32>, cell: vec2<i32>, padding: vec2<f32>
) -> bool {
  let displacement = second - first;
  let fromStart = vec2<f32>(cell) + vec2<f32>(0.5) - first;
  let firstProduct = displacement.x * fromStart.y;
  let secondProduct = displacement.y * fromStart.x;
  let radius = dot(abs(displacement.yx), vec2<f32>(0.5) + padding);
  let rounding = RELATIVE_ROUNDING * (1.0 + abs(firstProduct) + abs(secondProduct) + radius);
  return abs(firstProduct - secondProduct) <= radius + rounding;
}

fn isSweepPassable(
  anchor: vec2<i32>, first: PixelOffset, second: PixelOffset, clearance: f32
) -> bool {
  if (!isInsideGrid(anchor, first) || !isInsideGrid(anchor, second)) { return false; }
  let padding = max(first.error, second.error) + vec2<f32>(RELATIVE_ROUNDING);
  let extent = vec2<i32>(i32(GRID_WIDTH), i32(GRID_HEIGHT));
  let lower = max(-anchor,
    vec2<i32>(ceil(min(first.position, second.position) - padding)) - vec2<i32>(1));
  let upper = min(extent - vec2<i32>(1) - anchor,
    vec2<i32>(floor(max(first.position, second.position) + padding)));
  for (var rowOffset = 0i; rowOffset < MAXIMUM_SWEEP_AXIS_CELLS; rowOffset += 1i) {
    let row = lower.y + rowOffset;
    if (row > upper.y) { break; }
    for (var columnOffset = 0i; columnOffset < MAXIMUM_SWEEP_AXIS_CELLS; columnOffset += 1i) {
      let column = lower.x + columnOffset;
      if (column > upper.x) { break; }
      let cell = vec2<i32>(column, row);
      if (mayTouchCell(first.position, second.position, cell, padding) &&
          !isPassable(readCellValue(vec2<u32>(anchor + cell)), clearance)) {
        return false;
      }
    }
  }
  return true;
}
`;
