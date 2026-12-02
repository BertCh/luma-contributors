// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {fp64arithmetic, preprocess} from '@luma.gl/shaders';
import {EXACT_ORIENTATION_WGSL} from '../../analysis-core/kernels/exact-orientation-wgsl';

/** The integer predicates have no uniform users. Omit the classic-arithmetic binding. */
export const POINT_CLOUD_NORM_FP64_MODULE = {
  name: fp64arithmetic.name,
  source: preprocess(fp64arithmetic.source ?? '', {
    defines: {
      LUMA_FP64_INTEGER_ARITHMETIC: true,
      LUMA_FP64_PREDICATE_ONLY: true,
      LUMA_FP64_F32_INPUT_ONLY: true
    }
  }).replace(/^@group\(0\) @binding\(auto\) var<uniform> fp64arithmetic\s*:[^;]+;\n/m, '')
};

/** Float32 norm filter and exact comparison of squared displacements from finite coordinates. @internal */
export const POINT_CLOUD_NORM_COMPARISON_WGSL = `
// For normal values, subtraction/square/dot roundoff is bounded by gamma(5) per norm.
// 64 positive-float32 key steps conservatively cover both norms (including exponent transitions),
// the rounded cutoff, and fused/reassociated dot order. A device can also discard up to 3 * 2^-126
// per norm by flushing subnormal squares, even with a normal dot product. At 2^-100 the key step is
// 2^-123, so even flushing both norms adds less than one step to the error bound. Below that floor,
// compare original coordinates exactly.
fn pointCloudNormKeysSeparated(first: f32, second: f32) -> bool {
  let firstKey = bitcast<u32>(first) & 0x7fffffffu;
  let secondKey = bitcast<u32>(second) & 0x7fffffffu;
  let lowerKey = min(firstKey, secondKey);
  if (lowerKey < 0x0d800000u) { return false; }
  return max(firstKey, secondKey) - lowerKey > 64u;
}
${EXACT_ORIENTATION_WGSL}

// Products of f32 inputs are integers in units of 2^-298. Even the sum of all unsigned
// terms across both three-axis norms is below 2^261, so 18 little-endian words suffice.
const POINT_CLOUD_NORM_WORDS: u32 = 18u;

fn accumulatePointCloudNormProduct(
  accumulator: ptr<function, array<u32, POINT_CLOUD_NORM_WORDS>>,
  first: u32, second: u32, doubled: bool
) {
  let firstMagnitude = first & 0x7fffffffu;
  let secondMagnitude = second & 0x7fffffffu;
  if (firstMagnitude == 0u || secondMagnitude == 0u) { return; }
  let firstExponent = firstMagnitude >> 23u;
  let secondExponent = secondMagnitude >> 23u;
  let firstSignificand = (firstMagnitude & 0x7fffffu) | select(0u, 0x800000u, firstExponent != 0u);
  let secondSignificand = (secondMagnitude & 0x7fffffu) | select(0u, 0x800000u, secondExponent != 0u);
  let product = multiply24(firstSignificand, secondSignificand);
  let shift = max(firstExponent, 1u) + max(secondExponent, 1u) - 2u + u32(doubled);
  let firstWord = shift / 32u;
  let bit = shift % 32u;
  let low = product.x << bit;
  var middle = product.y << bit;
  var high = 0u;
  if (bit != 0u) {
    middle |= product.x >> (32u - bit);
    high = product.y >> (32u - bit);
  }
  var carry = 0u;
  for (var slot = firstWord; slot < POINT_CLOUD_NORM_WORDS; slot++) {
    let relative = slot - firstWord;
    var addend = 0u;
    if (relative == 0u) { addend = low; }
    else if (relative == 1u) { addend = middle; }
    else if (relative == 2u) { addend = high; }
    else if (carry == 0u) { break; }
    let partial = (*accumulator)[slot] + addend;
    let total = partial + carry;
    carry = u32(partial < addend || total < partial);
    (*accumulator)[slot] = total;
  }
}

fn accumulatePointCloudDisplacement(
  plus: ptr<function, array<u32, POINT_CLOUD_NORM_WORDS>>,
  minus: ptr<function, array<u32, POINT_CLOUD_NORM_WORDS>>,
  point: vec3u, query: vec3u
) {
  for (var axis = 0u; axis < 3u; axis++) {
    let first = point[axis];
    let second = query[axis];
    // Expand (point - query)^2 so even a coordinate lost in the f32 subtraction survives.
    if (((first ^ second) & 0x80000000u) == 0u) {
      accumulatePointCloudNormProduct(minus, first, second, true);
    } else {
      accumulatePointCloudNormProduct(plus, first, second, true);
    }
    accumulatePointCloudNormProduct(plus, first, first, false);
    accumulatePointCloudNormProduct(plus, second, second, false);
  }
}

fn comparePointCloudNorms(first: vec3f, firstQuery: vec3f, second: vec3f, secondQuery: vec3f) -> i32 {
  let firstBits = bitcast<vec3u>(first);
  let firstQueryBits = bitcast<vec3u>(firstQuery);
  let secondBits = bitcast<vec3u>(second);
  let secondQueryBits = bitcast<vec3u>(secondQuery);
  var positive: array<u32, POINT_CLOUD_NORM_WORDS>;
  var negative: array<u32, POINT_CLOUD_NORM_WORDS>;
  accumulatePointCloudDisplacement(&positive, &negative, firstBits, firstQueryBits);
  accumulatePointCloudDisplacement(&negative, &positive, secondBits, secondQueryBits);
  for (var slot = POINT_CLOUD_NORM_WORDS; slot > 0u; slot--) {
    let extra = positive[slot - 1u];
    let removed = negative[slot - 1u];
    if (extra != removed) { return select(-1, 1, extra > removed); }
  }
  return 0;
}
`;
