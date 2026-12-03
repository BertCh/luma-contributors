// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';

export const STREET_LAYOUT_INVALID_WGSL = 'const LAYOUT_INVALID: u32 = 1u;';
const STREET_RESULT_INCOMPLETE_WGSL = 'const RESULT_INCOMPLETE: u32 = 2u;';

export const VALIDATE_STREET_OFFSETS_WGSL = `
  let offset = streetOffsets[streetOffsetsOffset + index];
  var invalid = offset > SEGMENT_COUNT;
  if (index == 0u) {
    invalid = invalid || offset != 0u;
  } else {
    invalid = invalid || offset < streetOffsets[streetOffsetsOffset + index - 1u];
  }
  if (index == STREET_COUNT) { invalid = invalid || offset != SEGMENT_COUNT; }
  if (invalid) { atomicOr(&flags[flagsOffset], LAYOUT_INVALID); }`;

export const NORMALIZE_STREET_OFFSETS_WGSL = `
  let layoutValid = (flags[flagsOffset] & LAYOUT_INVALID) == 0u;
  safeOffsets[safeOffsetsOffset + index] = select(0u, streetOffsets[streetOffsetsOffset + index], layoutValid);`;

// The segmented reducer sums at most 2^23 terms per lane before its 256-lane tree. With this
// power-of-two cap even the all-maximum case stays in range, including the rounded intermediates.
export const STREET_SEGMENT_DECLARATIONS = `
const MAXIMUM_SEGMENT_LENGTH: f32 = 0x1p95f;
const MINIMUM_NORMAL_BITS: u32 = 0x00800000u;
fn isNonnegativeNormalOrZero(bits: u32) -> bool {
  return (bits & 0x7fffffffu) == 0u || (bits >= MINIMUM_NORMAL_BITS && bits < 0x7f800000u);
}`;
export const STREET_SEGMENT_WGSL = `
  let lengthBits = segmentLengths[segmentLengthsOffset + index];
  let chordBits = segmentEndpointDistances[segmentEndpointDistancesOffset + index];
  let lengthMagnitude = lengthBits & 0x7fffffffu;
  let chordMagnitude = chordBits & 0x7fffffffu;
  let accepted = isNonnegativeNormalOrZero(lengthBits) && isNonnegativeNormalOrZero(chordBits) &&
    chordMagnitude <= lengthMagnitude && lengthMagnitude <= bitcast<u32>(MAXIMUM_SEGMENT_LENGTH);
  validLengths[validLengthsOffset + index] = bitcast<f32>(select(0u, lengthMagnitude, accepted));
  validChords[validChordsOffset + index] = bitcast<f32>(select(0u, chordMagnitude, accepted));
  validSegments[validSegmentsOffset + index] = select(0u, 1u, accepted);`;

export const STREET_LENGTH_DECLARATIONS = `${STREET_LAYOUT_INVALID_WGSL}
${STREET_RESULT_INCOMPLETE_WGSL}
${IS_FINITE_VALUE_WGSL}
${GET_NAN_WGSL}`;

export const STREET_LENGTH_WGSL = `
  let layoutValid = (atomicLoad(&flags[flagsOffset]) & LAYOUT_INVALID) == 0u;
  let segmentTotal = safeOffsets[safeOffsetsOffset + index + 1u] - safeOffsets[safeOffsetsOffset + index];
  let acceptedCount = validCount[validCountOffset + index];
  let total = lengthSum[lengthSumOffset + index];
  let sumValid = layoutValid && isFiniteValue(total);
  let usable = sumValid && acceptedCount != 0u;
  if (layoutValid && (!sumValid || acceptedCount != segmentTotal)) {
    atomicOr(&flags[flagsOffset], RESULT_INCOMPLETE);
  }
  segmentCount[segmentCountOffset + index] = segmentTotal;
  sum[sumOffset + index] = select(getNaN(), total, sumValid);
  var average = getNaN();
  if (usable) { average = total / f32(acceptedCount); }
  mean[meanOffset + index] = average;
  validity[validityOffset + index] = select(0u, 1u, usable);`;

export const STREET_CIRCUITY_DECLARATIONS = `${STREET_RESULT_INCOMPLETE_WGSL}
const MAXIMUM_CIRCUITY: f32 = 0x1p127f;
${GET_NAN_WGSL}`;

export const STREET_CIRCUITY_WGSL = `
  let chord = chordSum[chordSumOffset + index];
  var ratio = getNaN();
  if (validity[validityOffset + index] != 0u && chord > 0.0) {
    let total = lengthSum[lengthSumOffset + index];
    // The sum is at most 2^126. Clamping the guard's operand keeps the multiplication in range.
    if (total <= min(chord, 1.0) * MAXIMUM_CIRCUITY) {
      ratio = total / chord;
    } else {
      atomicOr(&flags[flagsOffset], RESULT_INCOMPLETE);
    }
  }
  circuity[circuityOffset + index] = ratio;`;
