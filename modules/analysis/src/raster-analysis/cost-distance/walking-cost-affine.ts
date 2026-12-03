// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {getWGSLFloatLiteral} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  RASTER_GRID_ORTHOGONALITY_TOLERANCE,
  validateRasterGridOrthogonal
} from '../raster-band-utils';

// With at least one normal component per packed axis, flushing subnormals cannot erase that axis.
const MINIMUM_PACKED_AXIS_COMPONENT = 2 ** -126;

// Test |dot| / sqrt(dot² + cross²) <= 1 / denominator by comparing squared integers.
const ORTHOGONALITY_DENOMINATOR = Math.round(1 / RASTER_GRID_ORTHOGONALITY_TOLERANCE);
const SQUARED_DOT_FACTOR = BigInt(ORTHOGONALITY_DENOMINATOR) ** 2n - 1n;

/** A packed float32 word as a signed integer in units of 2^-149. */
function decodePackedWalkingCoordinate(bits: number): bigint {
  const exponent = (bits >>> 23) & 0xff;
  const significand = (bits & 0x7fffff) | (exponent === 0 ? 0 : 0x800000);
  const magnitude = BigInt(significand) << BigInt(Math.max(0, exponent - 1));
  return (bits >>> 31) !== 0 ? -magnitude : magnitude;
}

/** Validates the source affine and its four independently rounded parameter words. @internal */
export function validateRasterWalkingCostAffine(id: string, grid: GPURasterMetadata): void {
  validateRasterGridOrthogonal(id, grid);
  const [columnX, rowX, , columnY, rowY] = grid.affine;
  validateRequirement(
    id,
    isPackedWalkingCostAffineValid(
      [Math.fround(columnX), Math.fround(rowX), Math.fround(columnY), Math.fround(rowY)],
      false
    ),
    `grid.affine packed pixel axes must have finite float32 lengths, a component of magnitude at least 2^-126 per axis, and a normalized axis dot product within ${RASTER_GRID_ORTHOGONALITY_TOLERANCE} of zero`
  );
}

/** Checks live affine words at the start of the CPU solve. @internal */
export function isPackedWalkingCostAffineValid(
  parameters: ArrayLike<number>,
  latitudeDependent: boolean
): boolean {
  const columnX = parameters[0];
  const rowX = parameters[1];
  const columnY = parameters[2];
  const rowY = parameters[3];
  if (
    latitudeDependent &&
    (rowX !== 0 ||
      columnY !== 0 ||
      !Number.isFinite(parameters[4]) ||
      !Number.isFinite(parameters[5]))
  ) {
    return false;
  }
  const columnLength = Math.hypot(columnX, columnY);
  const rowLength = Math.hypot(rowX, rowY);
  if (
    !(Math.max(Math.abs(columnX), Math.abs(columnY)) >= MINIMUM_PACKED_AXIS_COMPONENT) ||
    !(Math.max(Math.abs(rowX), Math.abs(rowY)) >= MINIMUM_PACKED_AXIS_COMPONENT) ||
    !Number.isFinite(Math.fround(columnLength)) ||
    !Number.isFinite(Math.fround(rowLength))
  ) {
    return false;
  }
  if ((columnX === 0 || rowX === 0) && (columnY === 0 || rowY === 0)) return true;

  const words = new Uint32Array(Float32Array.of(columnX, columnY, rowX, rowY).buffer);
  const [columnXInteger, columnYInteger, rowXInteger, rowYInteger] = Array.from(
    words,
    decodePackedWalkingCoordinate
  );
  const dot = columnXInteger * rowXInteger + columnYInteger * rowYInteger;
  const cross = columnXInteger * rowYInteger - columnYInteger * rowXInteger;
  return dot * dot * SQUARED_DOT_FACTOR <= cross * cross;
}

// Both sides of the squared comparison expand to five signed terms. Each term is a product of
// four f32 significands and two integer factors (each at most 24 bits). Summing 144 base-256 digits
// covers all terms: the least possible bit is 2^-596, and the sum on either side is below 2^555.
const EXACT_WALKING_ANGLE_WGSL = /* wgsl */ `
fn addWalkingAngleTerm(
  total: ptr<function, array<u32, 144>>, coordinates: vec4<u32>, factors: vec2<u32>
) {
  let exponents = (coordinates >> vec4<u32>(23u)) & vec4<u32>(0xffu);
  let magnitudes = coordinates & vec4<u32>(0x7fffffffu);
  if (any(magnitudes == vec4<u32>(0u))) { return; }
  let significands = (coordinates & vec4<u32>(0x7fffffu)) |
    select(vec4<u32>(0x800000u), vec4<u32>(0u), exponents == vec4<u32>(0u));
  let shifts = max(exponents, vec4<u32>(1u)) - vec4<u32>(1u);
  let shift = shifts.x + shifts.y + shifts.z + shifts.w;
  var digits: array<u32, 18>;
  digits[0] = 1u;
  var multipliers = array<u32, 6>(
    significands.x, significands.y, significands.z, significands.w, factors.x, factors.y
  );
  for (var factor = 0u; factor < 6u; factor++) {
    var carry = 0u;
    // (255 * multiplier + carry) fits one u32 for a 24-bit multiplier.
    for (var digit = 0u; digit < 18u; digit++) {
      let product = digits[digit] * multipliers[factor] + carry;
      digits[digit] = product & 0xffu;
      carry = product >> 8u;
    }
  }
  let firstDigit = shift / 8u;
  var carry = 0u;
  for (var digit = 0u; digit < 18u; digit++) {
    let slot = firstDigit + digit;
    let sum = (*total)[slot] + (digits[digit] << (shift % 8u)) + carry;
    (*total)[slot] = sum & 0xffu;
    carry = sum >> 8u;
  }
  for (var slot = firstDigit + 18u; slot < 144u && carry != 0u; slot++) {
    let sum = (*total)[slot] + carry;
    (*total)[slot] = sum & 0xffu;
    carry = sum >> 8u;
  }
}

fn walkingAxesAreOrthogonal(columnAxis: vec2<f32>, rowAxis: vec2<f32>) -> bool {
  let column = bitcast<vec2<u32>>(columnAxis);
  let row = bitcast<vec2<u32>>(rowAxis);
  let columnZero = (column & vec2<u32>(0x7fffffffu)) == vec2<u32>(0u);
  let rowZero = (row & vec2<u32>(0x7fffffffu)) == vec2<u32>(0u);
  if ((columnZero.x || rowZero.x) && (columnZero.y || rowZero.y)) { return true; }

  // (denominator² - 1) * dot² <= cross². The abde mixed term changes sides by sign.
  let squaredDotFactors = vec2<u32>(${ORTHOGONALITY_DENOMINATOR - 1}u, ${ORTHOGONALITY_DENOMINATOR + 1}u);
  let mixedFactors = vec2<u32>(${ORTHOGONALITY_DENOMINATOR}u, ${2 * ORTHOGONALITY_DENOMINATOR}u);
  var left: array<u32, 144>;
  var right: array<u32, 144>;
  addWalkingAngleTerm(&left, vec4<u32>(column.x, column.x, row.x, row.x), squaredDotFactors);
  addWalkingAngleTerm(&left, vec4<u32>(column.y, column.y, row.y, row.y), squaredDotFactors);
  addWalkingAngleTerm(&right, vec4<u32>(column.x, column.x, row.y, row.y), vec2<u32>(1u));
  addWalkingAngleTerm(&right, vec4<u32>(column.y, column.y, row.x, row.x), vec2<u32>(1u));
  if (((column.x ^ column.y ^ row.x ^ row.y) >> 31u) == 0u) {
    addWalkingAngleTerm(&left, vec4<u32>(column, row), mixedFactors);
  } else {
    addWalkingAngleTerm(&right, vec4<u32>(column, row), mixedFactors);
  }
  for (var slot = 144u; slot > 0u; slot--) {
    if (left[slot - 1u] != right[slot - 1u]) { return left[slot - 1u] < right[slot - 1u]; }
  }
  return true;
}
`;

/** Checks the same live affine contract on the GPU. Requires `isFiniteValue`. @internal */
export function getWalkingCostAffineCheckWGSL(
  setting: (slot: number) => string,
  latitudeDependent: boolean
): string {
  // Check both zero sign encodings while preserving nonzero subnormal words in the axis check.
  const checkLatitudeDependent = latitudeDependent
    ? `if (((bitcast<u32>(rowAxis.x) | bitcast<u32>(columnAxis.y)) & 0x7fffffffu) != 0u ||
      !isFiniteValue(${setting(4)}) || !isFiniteValue(${setting(5)})) { return false; }`
    : '';
  const checkAngle = latitudeDependent ? '' : ' && walkingAxesAreOrthogonal(columnAxis, rowAxis)';
  return `${latitudeDependent ? '' : EXACT_WALKING_ANGLE_WGSL}
fn packedAffineIsValid() -> bool {
  let columnAxis = vec2<f32>(${setting(0)}, ${setting(2)});
  let rowAxis = vec2<f32>(${setting(1)}, ${setting(3)});
  ${checkLatitudeDependent}
  if (!isFiniteValue(columnAxis.x) || !isFiniteValue(columnAxis.y) ||
      !isFiniteValue(rowAxis.x) || !isFiniteValue(rowAxis.y)) { return false; }
  let columnScale = max(abs(columnAxis.x), abs(columnAxis.y));
  let rowScale = max(abs(rowAxis.x), abs(rowAxis.y));
  let minimumComponent = ${getWGSLFloatLiteral(MINIMUM_PACKED_AXIS_COMPONENT)};
  if (columnScale < minimumComponent || rowScale < minimumComponent) { return false; }
  // Scaling keeps length evaluation finite for intermediate values.
  return isFiniteValue(columnScale * length(columnAxis / columnScale)) &&
    isFiniteValue(rowScale * length(rowAxis / rowScale))${checkAngle};
}`;
}
