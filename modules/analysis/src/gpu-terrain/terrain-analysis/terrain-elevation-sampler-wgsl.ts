// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Positive-weight bilinear sampling over a packed elevation raster. @internal */
export const TERRAIN_ELEVATION_SAMPLER_WGSL = /* wgsl */ `fn isValidPixel(column: u32, row: u32) -> bool {
  return elevationValidity[elevationValidityOffset + row * WIDTH + column] != 0u;
}
fn getElevation(column: u32, row: u32) -> f32 {
  return elevationValues[elevationValuesOffset + row * WIDTH + column];
}
fn interpolateElevation(first: f32, second: f32, fraction: f32) -> f32 {
  if (fraction == 0.0 || first == second) { return first; }
  if (fraction == 1.0) { return second; }
  return mix(first, second, fraction);
}
// Bilinear elevation at a clamped pixel-center position; only positive-weight corners participate.
fn sampleElevation(position: vec2<f32>) -> vec2<f32> {
  let maximum = vec2<f32>(f32(WIDTH - 1u), f32(HEIGHT - 1u));
  let clamped = clamp(position, vec2<f32>(0.0), maximum);
  let base = vec2<u32>(floor(clamped));
  let next = min(base + vec2<u32>(1u), vec2<u32>(WIDTH - 1u, HEIGHT - 1u));
  let fraction = clamped - floor(clamped);
  let weights = vec4<f32>(
    (1.0 - fraction.x) * (1.0 - fraction.y), fraction.x * (1.0 - fraction.y),
    (1.0 - fraction.x) * fraction.y, fraction.x * fraction.y
  );
  // Neutral finite values for unused corners keep interpolation free of 0 * NaN.
  var corner00 = 0.0;
  var corner10 = 0.0;
  var corner01 = 0.0;
  var corner11 = 0.0;
  if (weights.x > 0.0) {
    corner00 = getElevation(base.x, base.y);
    if (!isFiniteValue(corner00)) { return vec2<f32>(0.0, 0.0); }
  }
  if (weights.y > 0.0) {
    corner10 = getElevation(next.x, base.y);
    if (!isFiniteValue(corner10)) { return vec2<f32>(0.0, 0.0); }
  }
  if (weights.z > 0.0) {
    corner01 = getElevation(base.x, next.y);
    if (!isFiniteValue(corner01)) { return vec2<f32>(0.0, 0.0); }
  }
  if (weights.w > 0.0) {
    corner11 = getElevation(next.x, next.y);
    if (!isFiniteValue(corner11)) { return vec2<f32>(0.0, 0.0); }
  }
  let top = interpolateElevation(corner00, corner10, fraction.x);
  let bottom = interpolateElevation(corner01, corner11, fraction.x);
  return vec2<f32>(interpolateElevation(top, bottom, fraction.y), 1.0);
}`;
