// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';

export const REGISTRATION_PYRAMID_FINITE_WGSL = /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
fn missingValue() -> f32 {
  var missingBits = 0x7fc00000u;
  return bitcast<f32>(missingBits);
}
`;

// The caller supplies denseImageValue. Zero-weight neighbors may be missing.
export const REGISTRATION_PYRAMID_SAMPLE_WGSL = /* wgsl */ `
fn interpolate(first: f32, second: f32, ratio: f32) -> f32 {
  if (ratio == 0.0) { return first; }
  if (!isFiniteValue(first) || !isFiniteValue(second)) { return missingValue(); }
  return mix(first, second, ratio);
}

fn sampleDenseImage(position: vec2<f32>, dimensions: vec2<u32>, movingBand: bool) -> f32 {
  let maximum = dimensions - vec2<u32>(1u);
  let bounded = clamp(position, vec2<f32>(0.0), vec2<f32>(maximum));
  let lower = vec2<u32>(floor(bounded));
  let upper = min(lower + vec2<u32>(1u), maximum);
  let ratio = fract(bounded);
  let upperRow = interpolate(
    denseImageValue(lower.y * dimensions.x + lower.x, movingBand),
    denseImageValue(lower.y * dimensions.x + upper.x, movingBand), ratio.x);
  if (ratio.y == 0.0) { return upperRow; }
  let lowerRow = interpolate(
    denseImageValue(upper.y * dimensions.x + lower.x, movingBand),
    denseImageValue(upper.y * dimensions.x + upper.x, movingBand), ratio.x);
  return interpolate(upperRow, lowerRow, ratio.y);
}
`;

// The caller supplies readGradientCell. Both sides are needed in the interior; at an
// edge the clamped pair gives the original Lucas–Kanade first-order one-sided difference.
export const REGISTRATION_PYRAMID_GRADIENT_WGSL = /* wgsl */ `
struct RegistrationGradientStencil {
  neighbors: vec4<f32>,
  span: vec2<f32>,
}

fn getRegistrationGradientStencil(position: vec2<i32>, dimensions: vec2<i32>)
    -> RegistrationGradientStencil {
  let before = max(position - vec2<i32>(1), vec2<i32>(0));
  let after = min(position + vec2<i32>(1), dimensions - vec2<i32>(1));
  let top = readGradientCell(vec2<i32>(position.x, before.y));
  let bottom = readGradientCell(vec2<i32>(position.x, after.y));
  let left = readGradientCell(vec2<i32>(before.x, position.y));
  let right = readGradientCell(vec2<i32>(after.x, position.y));
  return RegistrationGradientStencil(vec4<f32>(top, bottom, left, right), vec2<f32>(after - before));
}

fn isRegistrationGradientValid(stencil: RegistrationGradientStencil) -> bool {
  let values = stencil.neighbors;
  return isFiniteValue(values.x) && isFiniteValue(values.y) &&
    isFiniteValue(values.z) && isFiniteValue(values.w);
}

fn getRegistrationGradient(stencil: RegistrationGradientStencil, scale: f32) -> vec2<f32> {
  let values = stencil.neighbors;
  return vec2<f32>((values.w * scale - values.z * scale) / stencil.span.x,
    (values.y * scale - values.x * scale) / stencil.span.y);
}
`;
