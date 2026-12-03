// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

/** exp(value) - 1 near zero, where exp(value) can round to one. */
export const SMALL_EXPM1_WGSL = `
fn smallExpm1(value: f32) -> f32 {
  return value * (1.0 + value * (0.5 + value *
    (0.1666666667 + value * (0.0416666667 + value * 0.0083333333))));
}`;

export const SELU_WGSL =
  SMALL_EXPM1_WGSL +
  `
fn selu(value: f32) -> f32 {
  if (value > 0.0) { return 1.0507009873554805 * value; }
  var exponentialMinusOne: f32;
  if (value >= -0.0625) {
    exponentialMinusOne = smallExpm1(value);
  } else {
    exponentialMinusOne = exp(value) - 1.0;
  }
  return 1.0507009873554805 * 1.6732632423543772 * exponentialMinusOne;
}`;

export const SIGMOID_WGSL = `fn sigmoid(value: f32) -> f32 {
  let exponential = exp(-abs(value));
  return select(exponential, 1.0, value >= 0.0) / (1.0 + exponential);
}`;

type Shape = {width: number; height: number; channels: number};

/** Zero-extended bilinear sample, with a loader specialized for one ALIKED branch. */
export function sampleAlikedMap(name: string, shape: Shape): string {
  const {width, height, channels} = shape;
  return `
fn load_${name}(point: vec2i, channel: u32) -> f32 {
  if (any(point < vec2i(0)) || any(point >= vec2i(${width}, ${height}))) { return 0.0; }
  return ${name}[${name}Offset + (u32(point.y) * ${width}u + u32(point.x)) * ${channels}u + channel];
}
fn sample_${name}(point: vec2f, channel: u32) -> f32 {
  let corner = vec2i(floor(point));
  let fraction = fract(point);
  return mix(
    mix(load_${name}(corner, channel), load_${name}(corner + vec2i(1, 0), channel), fraction.x),
    mix(load_${name}(corner + vec2i(0, 1), channel), load_${name}(corner + vec2i(1, 1), channel), fraction.x),
    fraction.y);
}`;
}

/** Scale by the row maximum before squaring, including when the true norm exceeds float32. */
export function alikedNormalizeRow(width: number) {
  return `
struct AlikedNormalizedComponent { value: f32, valid: bool }
var<workgroup> normMagnitudeBits: array<u32, ${width}>;
var<workgroup> normSquares: array<f32, ${width}>;
fn normalizeAliked(value: f32, lane: u32) -> AlikedNormalizedComponent {
  // Unsigned magnitude encodings order finite, infinite, and NaN components without a float sentinel.
  normMagnitudeBits[lane] = bitcast<u32>(value) & 0x7fffffffu;
  workgroupBarrier();
  for (var stride = ${width / 2}u; stride != 0u; stride >>= 1u) {
    if (lane < stride) {
      normMagnitudeBits[lane] = max(normMagnitudeBits[lane], normMagnitudeBits[lane + stride]);
    }
    workgroupBarrier();
  }
  let magnitudeBits = normMagnitudeBits[0];
  let usable = magnitudeBits != 0u && magnitudeBits < 0x7f800000u;
  let scale = bitcast<f32>(select(0x3f800000u, magnitudeBits, usable));
  let finiteValue = select(0.0, value, usable);
  let scaled = finiteValue / scale;
  normSquares[lane] = scaled * scaled;
  workgroupBarrier();
  for (var stride = ${width / 2}u; stride != 0u; stride >>= 1u) {
    if (lane < stride) { normSquares[lane] += normSquares[lane + stride]; }
    workgroupBarrier();
  }
  let denominator = sqrt(normSquares[0]);
  let valid = usable && scale > 1e-12 / max(denominator, 1.0);
  var component = 0.0;
  if (valid) {
    component = scaled / denominator;
  } else {
    component = finiteValue / 1e-12;
  }
  return AlikedNormalizedComponent(component, valid);
}`;
}

export function alignedAlikedPosition(
  point: string,
  shape: Shape,
  paddedWidth: number,
  paddedHeight: number
): string {
  return `(${point} * vec2f(${shape.width - 1}.0 / ${paddedWidth - 1}.0, ${shape.height - 1}.0 / ${paddedHeight - 1}.0))`;
}
