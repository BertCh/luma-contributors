// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {FLOAT32_SCALE_DOWN_WGSL} from './float32-scale-down-wgsl';

/**
 * WGSL helpers shared by the colour contributors: the d3 scale transforms, and `rgba8` unpacking and blending. Requires `COLUMN_ORDERED_KEY_WGSL`.
 *
 * @internal
 */
export const COLOR_SCALE_WGSL = /* wgsl */ `
${FLOAT32_SCALE_DOWN_WGSL}
const NO_CLASS: u32 = 0xffffffffu;

fn signedPower(x: f32, exponent: f32) -> f32 {
  let magnitude = abs(x);
  if (magnitude == 0.0) {
    return 0.0;
  }
  let result = pow(magnitude, exponent);
  return select(result, -result, x < 0.0);
}

// Scale transform before normalisation. Codes: 0 linear, 1 sqrt, 2 pow, 3 log, 4 symlog.
fn transformValue(x: f32, scale: u32, exponent: f32, logFloor: f32) -> f32 {
  if (scale == 1u) {
    let magnitude = sqrt(abs(x));
    return select(magnitude, -magnitude, x < 0.0);
  }
  if (scale == 2u) {
    return signedPower(x, exponent);
  }
  if (scale == 3u) {
    var positive = x;
    if (!(positive > 0.0)) {
      positive = logFloor;
    }
    if (isNanBits(positive) || !(positive > 0.0)) {
      return getNaN();
    }
    return log(positive);
  }
  if (scale == 4u) {
    let magnitude = log(1.0 + abs(x));
    return select(magnitude, -magnitude, x < 0.0);
  }
  return x;
}

// Explicit native log mode keeps the legacy positive-floor transform unchanged.

fn transformColorValue(x: f32, scale: u32, exponent: f32, logFloor: f32, negativeLog: bool) -> f32 {
  if (scale == 9u) {
    if ((bitcast<u32>(x) & 0x7f800000u) == 0x7f800000u || x == 0.0 || (x < 0.0) != negativeLog) {
      return getNaN();
    }
    return select(log(abs(x)), -log(abs(x)), negativeLog);
  }
  return transformValue(x, scale, exponent, logFloor);
}

fn normalizeColorValue(value: f32, first: f32, last: f32) -> f32 {
  if (first == last && (bitcast<u32>(first) & 0x7f800000u) != 0x7f800000u) { return 0.5; }
  let magnitude = max(max(abs(first), abs(last)), abs(value));
  // Scale large finite values by 2^-66 exactly, preserving adjacent endpoints.
  // This keeps the subtraction finite and avoids subnormal reciprocals.
  let magnitudeBits = bitcast<u32>(magnitude);
  if (magnitudeBits > bitcast<u32>(1e19f) && magnitudeBits < 0x7f800000u) {
    let scaledFirst = scaleDownFloat32(first, 66u);
    return (scaleDownFloat32(value, 66u) - scaledFirst) / (scaleDownFloat32(last, 66u) - scaledFirst);
  }
  return (value - first) / (last - first);
}

fn unpackChannel(color: u32, channel: u32) -> f32 {
  return f32((color >> (channel * 8u)) & 0xffu);
}

fn packChannel(value: f32) -> u32 {
  return u32(clamp(floor(value + 0.5), 0.0, 255.0));
}

fn blendColors(first: u32, second: u32, fraction: f32) -> u32 {
  var result = 0u;
  for (var channel = 0u; channel < 4u; channel++) {
    let a = unpackChannel(first, channel);
    let b = unpackChannel(second, channel);
    result = result | (packChannel(a + (b - a) * fraction) << (channel * 8u));
  }
  return result;
}
`;
