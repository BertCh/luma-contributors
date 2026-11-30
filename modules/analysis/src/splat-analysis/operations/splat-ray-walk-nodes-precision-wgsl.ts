// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {ADDITION_ROUNDING_ERROR_WGSL} from '../../analysis-core/kernels/addition-rounding-error-wgsl';
import {MULTIPLICATION_ROUNDING_ERROR_WGSL} from '../../analysis-core/kernels/multiplication-rounding-error-wgsl';
import {GPU_SPLAT_MAXIMUM_ALPHA, GPU_SPLAT_TRANSMITTANCE_FLOOR} from './splat-limits';

function getSplitLiteral(value: number): string {
  const high = Math.fround(value);
  return `vec2f(${high}, ${value - high})`;
}

/**
 * Float32 high/residual arithmetic for ray geometry and serial compositing decisions.
 * The runtime zero word keeps shader contraction from swallowing explicitly rounded terms.
 *
 * @internal
 */
export const SPLAT_RAY_PRECISION_WGSL = /* wgsl */ `
${ADDITION_ROUNDING_ERROR_WGSL}
${MULTIPLICATION_ROUNDING_ERROR_WGSL}

var<private> rayRoundingMask: u32;
const RAY_CAPPED_ALPHA = ${getSplitLiteral(GPU_SPLAT_MAXIMUM_ALPHA)};
const RAY_CAPPED_COMPLEMENT = ${getSplitLiteral(0.01)};
const RAY_FLOOR_FACTOR = ${getSplitLiteral(Math.sqrt(GPU_SPLAT_TRANSMITTANCE_FLOOR))};

fn rayRound(value: f32) -> f32 {
  return bitcast<f32>(bitcast<u32>(value) ^ rayRoundingMask);
}

fn raySplitSum(first: f32, second: f32) -> vec2f {
  let high = rayRound(first + second);
  return vec2f(high, getAdditionRoundingError(first, second, high));
}

fn rayAdd(first: vec2f, second: vec2f) -> vec2f {
  let leading = raySplitSum(first.x, second.x);
  return raySplitSum(leading.x, (leading.y + first.y) + second.y);
}

fn rayMultiply(first: vec2f, second: vec2f) -> vec2f {
  let product = rayRound(first.x * second.x);
  let error = getMultiplicationRoundingError(first.x, second.x, product);
  return raySplitSum(product, (error + first.x * second.y) + first.y * second.x);
}

// Call only with a finite, normal nonzero divisor and a representable quotient.
fn rayDivide(numerator: vec2f, denominator: vec2f) -> vec2f {
  let quotient = rayRound(numerator.x / denominator.x);
  let error = rayAdd(numerator, -rayMultiply(denominator, vec2f(quotient, 0.0)));
  return raySplitSum(quotient, (error.x + error.y) / denominator.x);
}

fn raySqrt(squared: vec2f) -> vec2f {
  let root = rayRound(sqrt(squared.x));
  let error = rayAdd(squared, -rayMultiply(vec2f(root, 0.0), vec2f(root, 0.0)));
  return raySplitSum(root, (error.x + error.y) / (2.0 * root));
}

fn rayLess(first: vec2f, second: vec2f) -> bool {
  return first.x < second.x || (first.x == second.x && first.y < second.y);
}

// Geometry uses divisions and a square root. Resolve equality within the residual
// arithmetic's own rounding noise (2^-43 relative), far below one float32 ULP.
fn compareRayGeometry(first: vec2f, second: vec2f) -> i32 {
  let gap = rayAdd(first, -second).x;
  let tolerance: f32 = max(abs(first.x), abs(second.x)) * 0x1p-43f;
  if (abs(gap) <= tolerance) { return 0; }
  return select(-1, 1, gap > 0.0);
}

fn rayLiftVector(value: vec3f) -> mat3x2f {
  return mat3x2f(vec2f(value.x, 0.0), vec2f(value.y, 0.0), vec2f(value.z, 0.0));
}

fn rayDot(first: mat3x2f, second: mat3x2f) -> vec2f {
  return rayAdd(rayAdd(rayMultiply(first[0], second[0]), rayMultiply(first[1], second[1])),
    rayMultiply(first[2], second[2]));
}

fn rayCross(first: mat3x2f, second: mat3x2f) -> mat3x2f {
  return mat3x2f(
    rayAdd(rayMultiply(first[1], second[2]), -rayMultiply(first[2], second[1])),
    rayAdd(rayMultiply(first[2], second[0]), -rayMultiply(first[0], second[2])),
    rayAdd(rayMultiply(first[0], second[1]), -rayMultiply(first[1], second[0]))
  );
}

fn rayDivideVector(value: mat3x2f, scale: vec3f) -> mat3x2f {
  return mat3x2f(
    rayDivide(value[0], vec2f(scale.x, 0.0)),
    rayDivide(value[1], vec2f(scale.y, 0.0)),
    rayDivide(value[2], vec2f(scale.z, 0.0))
  );
}

fn rayRotateVector(value: mat3x2f, axes: mat3x3f) -> mat3x2f {
  return mat3x2f(
    rayDot(value, rayLiftVector(axes[0])),
    rayDot(value, rayLiftVector(axes[1])),
    rayDot(value, rayLiftVector(axes[2]))
  );
}

fn rayComplement(value: f32) -> vec2f {
  // Canonical decimal complement for the 0.99 cap and its encoded threshold.
  return select(raySplitSum(1.0, -value), RAY_CAPPED_COMPLEMENT, value == f32(${GPU_SPLAT_MAXIMUM_ALPHA}));
}

fn rayOpacity(transparency: vec2f) -> f32 {
  return clamp(rayAdd(vec2f(1.0, 0.0), -transparency).x, 0.0, 1.0);
}

fn rayReachesOpacity(transparency: vec2f, threshold: f32) -> bool {
  return isSplatFinite(threshold) && threshold < 1.0 &&
    !rayLess(rayComplement(threshold), transparency);
}
`;
