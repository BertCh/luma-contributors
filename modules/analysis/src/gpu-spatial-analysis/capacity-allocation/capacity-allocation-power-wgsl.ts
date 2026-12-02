// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Power-cost sign predicate for stored binary32 positions and weights. */
export const ALLOCATION_POWER_WGSL = /* wgsl */ `
// Each signed base-2^16 digit accumulates at most ten terms before carries. 432 bits in
// units of 2^-298 cover the admitted coordinates (|coordinate| <= 2^50) and any finite weight.
const POWER_DIGIT_COUNT: u32 = 27u;
alias AllocationPower = array<i32, POWER_DIGIT_COUNT>;

fn addAllocationPowerProduct(
  digits: ptr<function, AllocationPower>, first: u32, second: u32, doubleShift: u32, sign: i32
) {
  let firstSignificand = getAllocationSignificand(first);
  let secondSignificand = getAllocationSignificand(second);
  if (firstSignificand == 0u || secondSignificand == 0u) { return; }
  // Multiply two 24-bit significands exactly using 12-bit halves.
  let firstLow = firstSignificand & 0xfffu;
  let firstHigh = firstSignificand >> 12u;
  let secondLow = secondSignificand & 0xfffu;
  let secondHigh = secondSignificand >> 12u;
  let middle = firstHigh * secondLow + firstLow * secondHigh;
  let lower = firstLow * secondLow + ((middle & 0xfffu) << 12u);
  let upper = firstHigh * secondHigh + (middle >> 12u) + (lower >> 24u);
  let lowWord = (lower & 0xffffffu) | (upper << 24u);
  let pieces = vec3u(lowWord & 0xffffu, lowWord >> 16u, upper >> 8u);
  let shift = getAllocationMassShift(first) + getAllocationMassShift(second) + doubleShift;
  let firstDigit = shift / 16u;
  let offset = shift % 16u;
  let signedTerm = select(sign, -sign, ((first ^ second) >> 31u) != 0u);
  for (var piece = 0u; piece < 3u; piece++) {
    let packed = pieces[piece] << offset;
    (*digits)[firstDigit + piece] += signedTerm * i32(packed & 0xffffu);
    (*digits)[firstDigit + piece + 1u] += signedTerm * i32(packed >> 16u);
  }
}

fn isExactAllocationPowerLower(
  position: vec2u, site: vec2u, bestSite: vec2u, weight: u32, bestWeight: u32
) -> bool {
  var digits: AllocationPower;
  // Candidate minus incumbent after expanding the squares and canceling the point squares.
  for (var axis = 0u; axis < 2u; axis++) {
    if (site[axis] == bestSite[axis]) { continue; }
    addAllocationPowerProduct(&digits, site[axis], site[axis], 0u, 1);
    addAllocationPowerProduct(&digits, bestSite[axis], bestSite[axis], 0u, -1);
    addAllocationPowerProduct(&digits, position[axis], site[axis], 1u, -1);
    addAllocationPowerProduct(&digits, position[axis], bestSite[axis], 1u, 1);
  }
  addAllocationPowerProduct(&digits, bestWeight, 0x3f800000u, 0u, 1);
  addAllocationPowerProduct(&digits, weight, 0x3f800000u, 0u, -1);
  var carry = 0;
  for (var digit = 0u; digit < POWER_DIGIT_COUNT; digit++) {
    carry = (digits[digit] + carry) >> 16u;
  }
  // Arithmetic shifts propagate the sign through the top digit. A tie keeps the earlier site.
  return carry < 0;
}

fn getAllocationPowerDifference(first: vec2u, second: vec2u) -> PlanarDistanceVector {
  return PlanarDistanceVector(
    addPlanarDistanceValues(decodeAllocationValue(first.x), negatePlanarDistanceValue(decodeAllocationValue(second.x))),
    addPlanarDistanceValues(decodeAllocationValue(first.y), negatePlanarDistanceValue(decodeAllocationValue(second.y)))
  );
}

fn getAllocationNonzeroExponent(value: PlanarDistanceValue) -> i32 {
  return select(-1024, value.exponent, value.significand != 0.0);
}

fn getAllocationPowerAxisExponent(
  siteDifference: PlanarDistanceValue, fromSite: PlanarDistanceValue, fromBest: PlanarDistanceValue
) -> i32 {
  return getAllocationNonzeroExponent(siteDifference) +
    max(getAllocationNonzeroExponent(fromSite), getAllocationNonzeroExponent(fromBest));
}

fn isAllocationPowerLower(
  position: vec2u, site: vec2u, bestSite: vec2u, weight: u32, bestWeight: u32
) -> bool {
  if (all(site == bestSite) && weight == bestWeight) { return false; }
  let siteDifference = getAllocationPowerDifference(bestSite, site);
  let fromSite = getAllocationPowerDifference(position, site);
  let fromBest = getAllocationPowerDifference(position, bestSite);
  let pointSum = PlanarDistanceVector(
    addPlanarDistanceValues(fromSite.x, fromBest.x), addPlanarDistanceValues(fromSite.y, fromBest.y)
  );
  let weightDifference = addPlanarDistanceValues(
    decodeAllocationValue(bestWeight), negatePlanarDistanceValue(decodeAllocationValue(weight))
  );
  let costDifference = addPlanarDistanceValues(
    dotPlanarDistanceVectors(siteDifference, pointSum), weightDifference
  );
  let scaleExponent = max(getAllocationNonzeroExponent(weightDifference), max(
    getAllocationPowerAxisExponent(siteDifference.x, fromSite.x, fromBest.x),
    getAllocationPowerAxisExponent(siteDifference.y, fromSite.y, fromBest.y)
  ));
  // Each scaled difference has relative error at most one binary32 ulp. Bounding each
  // product by the sum of its two absolute terms also covers cancellation in pointSum.
  // The two products, weight difference and final additions together cost less than
  // 2^(scaleExponent - 16) in absolute error, including alignment and exponent rounding.
  if (costDifference.significand != 0.0 && costDifference.exponent > scaleExponent - 16) {
    return costDifference.significand < 0.0;
  }
  return isExactAllocationPowerLower(position, site, bestSite, weight, bestWeight);
}
`;
