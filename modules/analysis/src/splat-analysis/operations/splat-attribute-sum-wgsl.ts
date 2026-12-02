// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** WGSL accumulator for splat attribute raster blending (internal). */
// Compensate both ranges with the shared integer-recovered addition error. At most 2^16
// terms of magnitude <= 2^111 fit in the regular sum. Larger attributes are scaled by
// 2^-16, so even one full tile of float32 maxima fits in the scaled sum. Keeping the
// regular sum in its own units preserves small terms when large terms cancel.
export const SPLAT_ATTRIBUTE_SUM_WGSL = /* wgsl */ `
struct SplatAttributeAccumulator {
  regular: vec2f,
  scaled: vec2f,
  minimum: f32,
  maximum: f32,
}

fn addSplatAttributeValue(
  accumulator: ptr<function, SplatAttributeAccumulator>, value: f32, weight: f32
) {
  if (abs(value) > 0x1p111f) {
    // Rebase the normal value's exponent so a compiler cannot move the scale to a tiny weight.
    let scaledValue = bitcast<f32>(bitcast<u32>(value) - (16u << 23u));
    addSplatCompensated(&(*accumulator).scaled, scaledValue * weight);
  } else {
    addSplatCompensated(&(*accumulator).regular, value * weight);
  }
  (*accumulator).minimum = min((*accumulator).minimum, value);
  (*accumulator).maximum = max((*accumulator).maximum, value);
}

fn getSplatAttributeResult(
  accumulator: SplatAttributeAccumulator, divisor: f32, normalize: bool
) -> f32 {
  if (getSplatCompensated(accumulator.scaled) == 0.0) {
    let value = getSplatCompensated(accumulator.regular) / divisor;
    if (normalize) { return clamp(value, accumulator.minimum, accumulator.maximum); }
    return value;
  }

  var combined = accumulator.scaled;
  addSplatCompensated(&combined, accumulator.regular.x * 0x1p-16f);
  addSplatCompensated(&combined, accumulator.regular.y * 0x1p-16f);
  let scaled = getSplatCompensated(combined) / divisor;
  if (normalize) {
    // Rounding must preserve the convex range of a weighted mean. Clamp before restoring
    // the scale so division rounding at the float32 maximum cannot overflow the result.
    return clamp(scaled, accumulator.minimum * 0x1p-16f, accumulator.maximum * 0x1p-16f)
      * 0x1p16f;
  }
  if (abs(scaled) > 0x1.fffffep111f) {
    var nonfiniteWord = 0x7fc00000u;
    return bitcast<f32>(nonfiniteWord);
  }
  return scaled * 0x1p16f;
}
`;
