import{p as e,r as t}from"./wgsl-common-BKrfDSni.js";var n=`const LAYOUT_INVALID: u32 = 1u;`,r=`const RESULT_INCOMPLETE: u32 = 2u;`,i=`
  let offset = streetOffsets[streetOffsetsOffset + index];
  var invalid = offset > SEGMENT_COUNT;
  if (index == 0u) {
    invalid = invalid || offset != 0u;
  } else {
    invalid = invalid || offset < streetOffsets[streetOffsetsOffset + index - 1u];
  }
  if (index == STREET_COUNT) { invalid = invalid || offset != SEGMENT_COUNT; }
  if (invalid) { atomicOr(&flags[flagsOffset], LAYOUT_INVALID); }`,a=`
  let layoutValid = (flags[flagsOffset] & LAYOUT_INVALID) == 0u;
  safeOffsets[safeOffsetsOffset + index] = select(0u, streetOffsets[streetOffsetsOffset + index], layoutValid);`,o=`
const MAXIMUM_SEGMENT_LENGTH: f32 = 0x1p95f;
const MINIMUM_NORMAL_BITS: u32 = 0x00800000u;
fn isNonnegativeNormalOrZero(bits: u32) -> bool {
  return (bits & 0x7fffffffu) == 0u || (bits >= MINIMUM_NORMAL_BITS && bits < 0x7f800000u);
}`,s=`
  let lengthBits = segmentLengths[segmentLengthsOffset + index];
  let chordBits = segmentEndpointDistances[segmentEndpointDistancesOffset + index];
  let lengthMagnitude = lengthBits & 0x7fffffffu;
  let chordMagnitude = chordBits & 0x7fffffffu;
  let accepted = isNonnegativeNormalOrZero(lengthBits) && isNonnegativeNormalOrZero(chordBits) &&
    chordMagnitude <= lengthMagnitude && lengthMagnitude <= bitcast<u32>(MAXIMUM_SEGMENT_LENGTH);
  validLengths[validLengthsOffset + index] = bitcast<f32>(select(0u, lengthMagnitude, accepted));
  validChords[validChordsOffset + index] = bitcast<f32>(select(0u, chordMagnitude, accepted));
  validSegments[validSegmentsOffset + index] = select(0u, 1u, accepted);`,c=`${n}
${r}
${e}
${t}`,l=`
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
  validity[validityOffset + index] = select(0u, 1u, usable);`,u=`${r}
const MAXIMUM_CIRCUITY: f32 = 0x1p127f;
${t}`,d=`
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
  circuity[circuityOffset + index] = ratio;`;export{c as a,s as c,n as i,i as l,u as n,l as o,d as r,o as s,a as t};