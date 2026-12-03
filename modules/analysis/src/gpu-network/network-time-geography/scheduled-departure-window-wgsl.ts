// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Generates scheduled departures with two binary32 round-to-nearest-even steps.
 * GPU float operators may contract the multiply and add or round in either direction. Work on
 * the stored clock words so the same departure reaches the router on every device.
 */
export const SCHEDULED_DEPARTURE_WINDOW_WGSL = /* wgsl */ `
fn getClockSignificand(magnitude: u32) -> u32 {
  return (magnitude & 0x7fffffu) | select(0u, 0x800000u, magnitude >= 0x800000u);
}

// Keep discarded bits as a sticky low bit. The callers reserve three bits below the significand.
fn shiftClockRightWithSticky(value: u32, count: u32) -> u32 {
  if (count == 0u) { return value; }
  if (count >= 32u) { return select(0u, 1u, value != 0u); }
  return (value >> count) | select(0u, 1u, (value & ((1u << count) - 1u)) != 0u);
}

fn packClockWord(signBit: u32, extended: u32, effectiveExponent: u32) -> u32 {
  if (extended == 0u) { return signBit; }
  var magnitude = extended;
  var exponent = effectiveExponent;
  if (magnitude >= 0x8000000u) {
    magnitude = shiftClockRightWithSticky(magnitude, 1u);
    exponent++;
  } else {
    // Cancellation can lower the leading bit. Stop at the subnormal scale.
    let leftShift = min(countLeadingZeros(magnitude) - 5u, exponent - 1u);
    magnitude <<= leftShift;
    exponent -= leftShift;
  }
  var significand = magnitude >> 3u;
  let remainder = magnitude & 7u;
  if (remainder > 4u || (remainder == 4u && (significand & 1u) != 0u)) { significand++; }
  if (significand >= 0x1000000u) {
    significand >>= 1u;
    exponent++;
  }
  if (exponent >= 255u) { return signBit | 0x7f800000u; }
  let encodedExponent = select(exponent, 0u, significand < 0x800000u);
  return signBit | (encodedExponent << 23u) | (significand & 0x7fffffu);
}

fn getScheduledDepartureWord(firstWord: u32, stepWord: u32, departureIndex: u32) -> u32 {
  // The router rejects the negative sentinel. Use it for any nonfinite clock result.
  let invalidDeparture = 0xbf800000u;
  let firstMagnitude = firstWord & 0x7fffffffu;
  let stepMagnitude = stepWord & 0x7fffffffu;
  if (max(firstMagnitude, stepMagnitude) >= 0x7f800000u) { return invalidDeparture; }

  // The index is at most 59, so its exact product with a 24-bit significand fits in u32.
  let stepSign = stepWord & 0x80000000u;
  let product = getClockSignificand(stepMagnitude) * departureIndex;
  var offsetWord = stepSign;
  if (product != 0u) {
    let drop = 8u - min(8u, countLeadingZeros(product));
    var extended = product;
    if (drop > 3u) { extended = shiftClockRightWithSticky(product, drop - 3u); }
    else { extended <<= 3u - drop; }
    offsetWord = packClockWord(stepSign, extended, max(1u, stepMagnitude >> 23u) + drop);
  }
  let offsetMagnitude = offsetWord & 0x7fffffffu;
  if (offsetMagnitude >= 0x7f800000u) { return invalidDeparture; }

  let firstIsLarger = firstMagnitude >= offsetMagnitude;
  let largerWord = select(offsetWord, firstWord, firstIsLarger);
  let larger = max(firstMagnitude, offsetMagnitude);
  let smaller = min(firstMagnitude, offsetMagnitude);
  let exponent = max(1u, larger >> 23u);
  let gap = exponent - max(1u, smaller >> 23u);
  let expanded = getClockSignificand(larger) << 3u;
  let aligned = shiftClockRightWithSticky(getClockSignificand(smaller) << 3u, gap);
  let oppositeSigns = ((firstWord ^ offsetWord) & 0x80000000u) != 0u;
  let sum = select(expanded + aligned, expanded - aligned, oppositeSigns);
  if (sum == 0u && oppositeSigns) { return 0u; }

  let departureWord = packClockWord(largerWord & 0x80000000u, sum, exponent);
  // Classify negative subnormals by bits before any device can flush them to zero.
  if (departureWord > 0x80000000u || departureWord == 0x7f800000u) { return invalidDeparture; }
  return departureWord;
}
`;
