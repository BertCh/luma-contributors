// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) Robert Christie
// SPDX-FileCopyrightText: Copyright (c) Rigi contributors

import {CERTIFIED_DECISION_UNCERTAIN} from './certified-decision-parameters';

/**
 * Binding-free WGSL helpers. Pass the raw binary32 words. All three helpers return -1, +1,
 * or CERTIFIED_DECISION_UNCERTAIN. Geometry producers mark inexact conversions with a NaN
 * word before passing the coordinates. An unmarked coordinate must equal its source value.
 */
export const CERTIFIED_DECISION_WGSL = /* wgsl */ `
const CERTIFIED_DECISION_UNCERTAIN: i32 = ${CERTIFIED_DECISION_UNCERTAIN}i;

fn certifiedDecisionSign(estimate: f32, bound: f32) -> i32 {
  if (estimate > bound) { return 1i; }
  if (estimate < -bound) { return -1i; }
  return CERTIFIED_DECISION_UNCERTAIN;
}

// Work on integer bits before interpreting the number. WGSL can flush subnormals, and its
// finite-math assumption makes a floating-point NaN/Infinity check unsuitable here.
// This also rejects the packer's NaN word for inexact coordinate conversions.
fn certifiedDecisionMagnitudeInRange(bits: u32, minimum: u32, maximum: u32) -> bool {
  let magnitude = bits & 0x7fffffffu;
  return magnitude == 0u || (magnitude >= minimum && magnitude <= maximum);
}

fn certifiedDecisionPointInRange(words: vec2u) -> bool {
  let minimum = bitcast<u32>(0x1p-8f);
  let maximum = bitcast<u32>(0x1p20f);
  return certifiedDecisionMagnitudeInRange(words.x, minimum, maximum) &&
    certifiedDecisionMagnitudeInRange(words.y, minimum, maximum);
}

// x is the signed cross product; y is the sum of its absolute monomials.
fn certifiedDecisionCross(first: vec2f, second: vec2f) -> vec2f {
  let forward = first.x * second.y;
  let backward = first.y * second.x;
  return vec2f(forward - backward, abs(forward) + abs(backward));
}

fn certifiedDecisionLift(position: vec2f) -> f32 {
  return position.x * position.x + position.y * position.y;
}

// WGSL permits either adjacent rounding result, so use u = 2^-23. A monomial passes
// through at most 4 factors of (1 +/- u) in orientation and 11 in incircle, including
// coordinate subtraction and the final sum. The computed absolute sum can round down
// by the same depth. The 64u factor covers both, as well as the binary64 evaluation.
// Apply the floor before multiplication so the bound stays normal even if the
// permanent is zero or as small as 2^-124. See the GN-RIGI-11 design note.
fn certifiedDecisionDeterminantSign(determinant: f32, permanent: f32) -> i32 {
  let bound = max(permanent, 0x1p-106f) * 0x1p-17f;
  return certifiedDecisionSign(determinant, bound);
}

// Positive for a counterclockwise turn from first through second to third.
fn certifiedOrientationDecision(first: vec2u, second: vec2u, third: vec2u) -> i32 {
  if (!(certifiedDecisionPointInRange(first) && certifiedDecisionPointInRange(second) &&
        certifiedDecisionPointInRange(third))) {
    return CERTIFIED_DECISION_UNCERTAIN;
  }
  let origin = bitcast<vec2f>(third);
  let crossTerms = certifiedDecisionCross(
    bitcast<vec2f>(first) - origin, bitcast<vec2f>(second) - origin);
  return certifiedDecisionDeterminantSign(crossTerms.x, crossTerms.y);
}

// Positive for a query inside a counterclockwise circle; reversing the order flips the sign.
fn certifiedIncircleDecision(first: vec2u, second: vec2u, third: vec2u, query: vec2u) -> i32 {
  if (!(certifiedDecisionPointInRange(first) && certifiedDecisionPointInRange(second) &&
        certifiedDecisionPointInRange(third) && certifiedDecisionPointInRange(query))) {
    return CERTIFIED_DECISION_UNCERTAIN;
  }
  let origin = bitcast<vec2f>(query);
  let firstDelta = bitcast<vec2f>(first) - origin;
  let secondDelta = bitcast<vec2f>(second) - origin;
  let thirdDelta = bitcast<vec2f>(third) - origin;
  let firstTerm = certifiedDecisionLift(firstDelta) * certifiedDecisionCross(secondDelta, thirdDelta);
  let secondTerm = certifiedDecisionLift(secondDelta) * certifiedDecisionCross(thirdDelta, firstDelta);
  let thirdTerm = certifiedDecisionLift(thirdDelta) * certifiedDecisionCross(firstDelta, secondDelta);
  let terms = firstTerm + secondTerm + thirdTerm;
  return certifiedDecisionDeterminantSign(terms.x, terms.y);
}

// Words are (estimate, threshold, estimate absolute error, threshold absolute error).
// The error words must enclose the CPU operands relative to the encoded centers.
fn certifiedThresholdDecision(words: vec4u) -> i32 {
  let minimum = bitcast<u32>(0x1p-100f);
  let maximum = bitcast<u32>(0x1p100f);
  if (!(certifiedDecisionMagnitudeInRange(words.x, minimum, maximum) &&
        certifiedDecisionMagnitudeInRange(words.y, minimum, maximum) &&
        certifiedDecisionMagnitudeInRange(words.z, minimum, maximum) &&
        certifiedDecisionMagnitudeInRange(words.w, minimum, maximum))) {
    return CERTIFIED_DECISION_UNCERTAIN;
  }
  // Accept either sign of zero. Reject all other negative radii before arithmetic.
  if (words.z > 0x80000000u || words.w > 0x80000000u) {
    return CERTIFIED_DECISION_UNCERTAIN;
  }
  let values = bitcast<vec4f>(words);
  let difference = values.x - values.y;
  // (1-u)^2 * (1+8u) > 1+u: cover downward rounding of the radius sum and its
  // inflation, plus upward rounding of the magnitude of the computed difference.
  let bound = (values.z + values.w) * (1.0f + 0x1p-20f);
  return certifiedDecisionSign(difference, bound);
}
`;
