// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Exact cutoff for a forward Int64 duration and a stored float32 gap limit. Requires `TIME_WORDS_WGSL`. @internal */
export const TRAJECTORY_WORD_GAP_WGSL = /* wgsl */ `
fn exceedsTrajectoryWordGap(earlier: vec2<u32>, later: vec2<u32>, gapLimitBits: u32) -> bool {
  // Positive floats order by their bits. Zero, negative encodings, NaNs and limits at
  // least 2^64 (0x5f800000, including +infinity) cannot reject a segment.
  if (gapLimitBits == 0u || gapLimitBits >= 0x5f800000u) { return false; }
  if (timeWordsCompare(later, earlier) <= 0i) { return false; }
  if (gapLimitBits < 0x3f800000u) { return true; } // Every positive duration is at least one tick.

  // A whole-tick duration exceeds the represented limit exactly when it exceeds its floor.
  let exponent = (gapLimitBits >> 23u) - 127u;
  let significand = (gapLimitBits & 0x007fffffu) | 0x00800000u;
  var limitWords: vec2<u32>;
  if (exponent <= 23u) {
    // wgsl_reflect can read >> as two > tokens in the first argument of vec2<u32>.
    let wholeTicks = significand >> (23u - exponent);
    limitWords = vec2<u32>(wholeTicks, 0u);
  } else if (exponent < 55u) {
    let shift = exponent - 23u;
    limitWords = vec2<u32>(significand << shift, significand >> (32u - shift));
  } else {
    limitWords = vec2<u32>(0u, significand << (exponent - 55u));
  }

  // The timestamps are signed, but their ordered difference spans the unsigned 64-bit range.
  let durationWords = timeWordsSubtract(later, earlier);
  return durationWords.y > limitWords.y ||
    (durationWords.y == limitWords.y && durationWords.x > limitWords.x);
}
`;
