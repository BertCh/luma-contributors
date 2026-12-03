// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/**
 * Generates signed fixed-point arithmetic in units of 2^-298 for finite binary32 products.
 * The caller sizes the little-endian two's-complement accumulator and converts the result.
 * Include UINT64_WGSL in the module for multiplyUint32Wide (high word, low word).
 * @internal
 */
export function getExactFloat32ProductWGSL(wordCount: number): string {
  return /* wgsl */ `
fn getExactFloat32Significand(bits: u32) -> u32 {
  return (bits & 0x007fffffu) | select(0u, 0x00800000u, (bits & 0x7f800000u) != 0u);
}

// A coordinate is significand * 2^(shift - 149), including subnormals.
fn getExactFloat32Shift(bits: u32) -> u32 {
  return max((bits >> 23u) & 255u, 1u) - 1u;
}

// Accumulate the signed, shifted magnitude of up to three little-endian words.
fn addExactShiftedMagnitude(
  accumulator: ptr<function, array<u32, ${wordCount}>>,
  magnitude: vec3u,
  bitOffset: u32,
  subtract: bool
) {
  let firstWord = bitOffset / 32u;
  let bit = bitOffset % 32u;
  var words = vec4u(magnitude << vec3u(bit), 0u);
  if (bit != 0u) {
    words |= vec4u(0u, magnitude) >> vec4u(32u - bit);
  }
  var carry = 0u;
  // contract-allow: single-invocation carry or borrow through at most ${wordCount} accumulator words.
  for (var word = firstWord; word < ${wordCount}u; word++) {
    let relative = word - firstWord;
    var addend = 0u;
    if (relative < 4u) {
      addend = words[relative];
    } else if (carry == 0u) {
      break;
    }
    let previous = (*accumulator)[word];
    if (subtract) {
      let partial = previous - addend;
      (*accumulator)[word] = partial - carry;
      carry = select(0u, 1u, previous < addend || partial < carry);
    } else {
      let partial = previous + addend;
      let total = partial + carry;
      (*accumulator)[word] = total;
      carry = select(0u, 1u, partial < previous || total < partial);
    }
  }
}

fn addExactFloat32Product(
  accumulator: ptr<function, array<u32, ${wordCount}>>,
  firstBits: u32,
  secondBits: u32,
  factor: u32,
  subtract: bool
) {
  let first = getExactFloat32Significand(firstBits);
  let second = getExactFloat32Significand(secondBits);
  if (first == 0u || second == 0u || factor == 0u) { return; }
  let product = multiplyUint32Wide(first, second);
  var magnitude = vec3u(product.y, product.x, 0u);
  if (factor != 1u) {
    let lower = multiplyUint32Wide(product.y, factor);
    let upper = multiplyUint32Wide(product.x, factor);
    let middle = lower.x + upper.y;
    magnitude = vec3u(lower.y, middle, upper.x + select(0u, 1u, middle < lower.x));
  }
  let bitOffset = getExactFloat32Shift(firstBits) + getExactFloat32Shift(secondBits);
  let negative = (((firstBits ^ secondBits) >> 31u) != 0u) != subtract;
  addExactShiftedMagnitude(accumulator, magnitude, bitOffset, negative);
}
`;
}
