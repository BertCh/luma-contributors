// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

export const PINHOLE_CAMERA_RAY_WGSL = /* wgsl */ `
struct ScaledPinholeRay {
  components: vec3f,
  exponent: i32,
}

fn alignPinholeComponent(value: f32, exponent: i32) -> f32 {
  return select(0.0, ldexp(value, clamp(exponent, -126, 0)), exponent >= -126);
}

// Keep the homogeneous products in mantissa/exponent form: (x*fy - skew*y, y*fx, fx*fy).
// Only divide by the focal mantissas. The common ray exponent may exceed the float32 range.
fn getScaledPinholeRay(pixel: vec2f, principal: vec2f, focal: vec2f, skew: f32) -> ScaledPinholeRay {
  let offset = frexp(pixel - principal);
  let focalParts = frexp(focal);
  let skewParts = frexp(skew);
  let first = offset.fract.x * focalParts.fract.y;
  let second = skewParts.fract * offset.fract.y;
  let firstExponent = offset.exp.x + focalParts.exp.y;
  let secondExponent = skewParts.exp + offset.exp.y;
  let rightScale = max(select(-1024, firstExponent, first != 0.0),
                       select(-1024, secondExponent, second != 0.0));
  // Keep the cancellation accurate when the skew product nearly equals the first product.
  let scaledOffset = alignPinholeComponent(offset.fract.x, firstExponent - rightScale);
  let scaledSkew = alignPinholeComponent(skewParts.fract, secondExponent - rightScale);
  let roundedSecond = scaledSkew * offset.fract.y;
  let rightParts = frexp(fma(scaledOffset, focalParts.fract.y, -roundedSecond) -
                        fma(scaledSkew, offset.fract.y, -roundedSecond));
  let rightExponent = rightScale + rightParts.exp - focalParts.exp.x - focalParts.exp.y;
  let downExponent = offset.exp.y - focalParts.exp.y;
  let exponent = max(max(0, select(0, rightExponent, rightParts.fract != 0.0)),
                     select(0, downExponent, offset.fract.y != 0.0));
  let right = rightParts.fract / (focalParts.fract.x * focalParts.fract.y);
  let down = offset.fract.y / focalParts.fract.y;
  return ScaledPinholeRay(vec3f(alignPinholeComponent(right, rightExponent - exponent),
                               alignPinholeComponent(down, downExponent - exponent),
                               alignPinholeComponent(1.0, -exponent)), exponent);
}
`;
