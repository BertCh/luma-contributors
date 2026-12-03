// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Exact inclusive gap comparison over finite binary32 keys and a packed binary32 tolerance. */
export const AS_OF_JOIN_FLOAT_TOLERANCE_WGSL = /* wgsl */ `
fn getTimeMagnitudeSignificand(magnitude: u32) -> u32 {
  return (magnitude & 0x7fffffu) | select(0u, 0x800000u, magnitude >= 0x800000u);
}

// Compare the sum of two nonnegative finite magnitudes to a third. Positive float bit patterns
// already compare in magnitude order. If bound is between larger and twice larger, align at
// larger's exponent: only a single left shift can be needed, and the remainder fits 24 bits.
// Re-encode that exact remainder to compare the smaller addend, even at subnormal precision.
fn compareTimeMagnitudeSum(first: u32, second: u32, bound: u32) -> i32 {
  let larger = max(first, second);
  let smaller = min(first, second);
  if (bound < larger) { return 1i; }
  if (bound == larger) { return select(1i, 0i, smaller == 0u); }
  let largerExponent = max(1u, larger >> 23u);
  let boundExponent = max(1u, bound >> 23u);
  let exponentGap = boundExponent - largerExponent;
  let largerSignificand = getTimeMagnitudeSignificand(larger);
  let boundSignificand = getTimeMagnitudeSignificand(bound);
  if (exponentGap > 1u || (exponentGap == 1u && boundSignificand > largerSignificand)) {
    return -1i;
  }
  let remainder = (boundSignificand << exponentGap) - largerSignificand;
  let shift = min(countLeadingZeros(remainder) - 8u, largerExponent - 1u);
  let normalizedSignificand = remainder << shift;
  let remainderBits = ((largerExponent - shift - 1u) << 23u) + normalizedSignificand;
  if (smaller == remainderBits) { return 0i; }
  return select(-1i, 1i, smaller > remainderBits);
}

fn withinTolerance(timeBits: u32, timeKey: u32, candidateKey: u32, toleranceBits: u32) -> bool {
  let tolerance = toleranceBits & 0x7fffffffu;
  if (tolerance == 0u) { return timeKey == candidateKey; }
  if (tolerance >= 0x7f800000u || (toleranceBits & 0x80000000u) != 0u) { return false; }
  let candidateBits = select(~candidateKey, candidateKey ^ 0x80000000u, candidateKey >= 0x80000000u);
  let timeMagnitude = timeBits & 0x7fffffffu;
  let candidateMagnitude = candidateBits & 0x7fffffffu;
  let timeNegative = timeKey < 0x80000000u;
  let candidateNegative = candidateKey < 0x80000000u;
  // Candidate <= time. For same-sign times, add tolerance to the smaller magnitude.
  if (timeNegative) {
    return compareTimeMagnitudeSum(timeMagnitude, tolerance, candidateMagnitude) >= 0i;
  }
  if (!candidateNegative) {
    return compareTimeMagnitudeSum(candidateMagnitude, tolerance, timeMagnitude) >= 0i;
  }
  return compareTimeMagnitudeSum(timeMagnitude, candidateMagnitude, tolerance) <= 0i;
}
`;
