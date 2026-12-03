// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// Frozen accumulator declarations from the pre-sprint operators at 98487ab5c.
// Keep the old expressions so headless tests can compare their actual backend rounding.
export const LEGACY_SECTION_COLOR_SUM_WGSL = /* wgsl */ `
struct SplatSectionColorAccumulator {
  sum: vec2f,
  scaled: bool,
  minimum: f32,
  maximum: f32,
}

fn wouldSplatSectionSumOverflow(first: f32, second: f32) -> bool {
  let firstWord = bitcast<u32>(first);
  let secondWord = bitcast<u32>(second);
  let firstMagnitude = firstWord & 0x7fffffffu;
  let secondMagnitude = secondWord & 0x7fffffffu;
  let larger = max(firstMagnitude, secondMagnitude);
  if (larger < 0x7f000000u || ((firstWord ^ secondWord) & 0x80000000u) != 0u) {
    return false;
  }
  // The top float32 binade starts at 2^127 and its words are 2^104 apart.
  // A same-sign addition rounds to overflow half a step above the final finite word.
  let headroom: f32 = (f32(0x7f7fffffu - larger) + 0.5) * 0x1p104f;
  return bitcast<f32>(min(firstMagnitude, secondMagnitude)) >= headroom;
}

fn scaleSplatSectionColor(value: f32) -> f32 {
  // Reserve a bit of headroom beyond the 2^16 tile limit for accumulated rounding.
  // Rebase normal results in integer space to keep the scale on the weighted product.
  let word = bitcast<u32>(value);
  if ((word & 0x7f800000u) >= (18u << 23u)) {
    return bitcast<f32>(word - (17u << 23u));
  }
  return value * 0x1p-17f;
}

fn addSplatSectionColor(
  accumulator: SplatSectionColorAccumulator, value: f32, weighted: f32
) -> SplatSectionColorAccumulator {
  var sum = accumulator.sum;
  var scaled = accumulator.scaled;
  var term = weighted;
  if (!scaled && wouldSplatSectionSumOverflow(sum.x, weighted)) {
    sum = vec2f(scaleSplatSectionColor(sum.x), scaleSplatSectionColor(sum.y));
    scaled = true;
  }
  if (scaled) {
    term = scaleSplatSectionColor(weighted);
  }
  return SplatSectionColorAccumulator(
    addSplatCompensatedValue(sum, term), scaled,
    min(accumulator.minimum, value), max(accumulator.maximum, value));
}

fn finishSplatSectionColorSum(accumulator: SplatSectionColorAccumulator, density: f32) -> vec2f {
  let sum = accumulator.sum;
  if (accumulator.scaled) {
    return vec2f(getSplatCompensated(sum), 0x1p17f);
  }
  if (wouldSplatSectionSumOverflow(sum.x, sum.y)) {
    let scaled = vec2f(scaleSplatSectionColor(sum.x), scaleSplatSectionColor(sum.y));
    return vec2f(getSplatCompensated(scaled), 0x1p17f);
  }
  let numerator = getSplatCompensated(sum);
  // For density below one, rounding the numerator and density independently can overflow
  // the division even when the exact mean is finite.
  if (density < 1.0 && abs(numerator) >= density * 0x1p127f) {
    return vec2f(scaleSplatSectionColor(numerator), 0x1p17f);
  }
  return vec2f(numerator, 1.0);
}

fn restoreSplatSectionColor(accumulator: SplatSectionColorAccumulator, mean: f32, scale: f32) -> f32 {
  if (scale == 1.0) { return mean; }
  // Keep the weighted mean in its convex range before restoring the scale.
  return clamp(mean, accumulator.minimum * 0x1p-17f, accumulator.maximum * 0x1p-17f) * scale;
}
`;

export const LEGACY_ATTRIBUTE_SUM_WGSL = /* wgsl */ `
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
