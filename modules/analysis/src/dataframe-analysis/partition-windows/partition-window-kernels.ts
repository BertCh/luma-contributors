// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getExactFloat32ProductWGSL} from '../../analysis-core/kernels/exact-float32-product-wgsl';
import {UINT64_WGSL} from '../../analysis-core/kernels/uint64-wgsl';
import {IS_FINITE_VALUE_BITS_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  PARTITION_WINDOW_ACCUMULATOR_WORD_COUNT,
  PARTITION_WINDOW_PREFIX_WORD_COUNT
} from './partition-window-parameters';

const PREFIX_LAYOUT_WGSL = /* wgsl */ `
const ACCUMULATOR_WORD_COUNT: u32 = ${PARTITION_WINDOW_ACCUMULATOR_WORD_COUNT}u;
const PREFIX_WORD_COUNT: u32 = ${PARTITION_WINDOW_PREFIX_WORD_COUNT}u;
`;
const ACCUMULATOR_TYPE_WGSL = /* wgsl */ `
alias WindowTotal = array<u32, ${PARTITION_WINDOW_ACCUMULATOR_WORD_COUNT}>;
const SIGN_BIT: u32 = 0x80000000u;
`;
const ACCUMULATOR_LOAD_EXPRESSIONS = Array.from(
  {length: PARTITION_WINDOW_ACCUMULATOR_WORD_COUNT},
  (_, wordIndex) => `prefixInput[prefixRow + ${wordIndex}u]`
);

const WINDOW_NULL_VALUE_WGSL = /* wgsl */ `
${IS_FINITE_VALUE_BITS_WGSL}
const NULL_VALUE_BITS: u32 = 0x7fc00000u;
`;

/** Shared observation decoding for both prefix and neighbor reads. @internal */
export function getWindowObservationWGSL(hasObservationValidity: boolean): string {
  return /* wgsl */ `
${WINDOW_NULL_VALUE_WGSL}
fn readObservationBits(sourceRow: u32) -> u32 {
  let valueBits = observations[observationsOffset + sourceRow];
  let isPresent = ${
    hasObservationValidity
      ? 'observationValidity[observationValidityOffset + sourceRow] != 0u'
      : 'true'
  };
  return select(NULL_VALUE_BITS, valueBits, isPresent && isFiniteValueBits(valueBits));
}
`;
}

export const WINDOW_PREFIX_INITIALIZE_WGSL = {
  declarations: /* wgsl */ `
${PREFIX_LAYOUT_WGSL}
${ACCUMULATOR_TYPE_WGSL}
${UINT64_WGSL}
${getExactFloat32ProductWGSL(PARTITION_WINDOW_ACCUMULATOR_WORD_COUNT)}
`,
  body: /* wgsl */ `
  let sourceRow = sortedRows[sortedRowsOffset + index];
  let valueBits = readObservationBits(sourceRow);
  let hasValue = isFiniteValueBits(valueBits);
  var total: WindowTotal;
  if (hasValue) {
    // A binary32 value is significand * 2^(shift - 149), including subnormals.
    addExactShiftedMagnitude(&total, vec3u(getExactFloat32Significand(valueBits), 0u, 0u),
      getExactFloat32Shift(valueBits), (valueBits & SIGN_BIT) != 0u);
  }
  let destination = prefixOutputOffset + index * PREFIX_WORD_COUNT;
  for (var wordIndex = 0u; wordIndex < ACCUMULATOR_WORD_COUNT; wordIndex++) {
    prefixOutput[destination + wordIndex] = total[wordIndex];
  }
  prefixOutput[destination + ACCUMULATOR_WORD_COUNT] = u32(hasValue);
`
};

export const WINDOW_PREFIX_MERGE_WGSL = {
  declarations: /* wgsl */ `
${PREFIX_LAYOUT_WGSL}
override WINDOW_STRIDE: u32;
`,
  body: /* wgsl */ `
  let currentRow = prefixInputOffset + index * PREFIX_WORD_COUNT;
  let destination = prefixOutputOffset + index * PREFIX_WORD_COUNT;
  let canMerge = partitionPositions[partitionPositionsOffset + index] >= WINDOW_STRIDE;
  if (canMerge) {
    // Each input already covers up to WINDOW_STRIDE trailing rows in this partition.
    let precedingRow = currentRow - WINDOW_STRIDE * PREFIX_WORD_COUNT;
    var carry = 0u;
    for (var wordIndex = 0u; wordIndex < ACCUMULATOR_WORD_COUNT; wordIndex++) {
      let currentWord = prefixInput[currentRow + wordIndex];
      let precedingWord = prefixInput[precedingRow + wordIndex];
      let partial = currentWord + precedingWord;
      let combined = partial + carry;
      carry = u32(partial < currentWord || combined < partial);
      prefixOutput[destination + wordIndex] = combined;
    }
    prefixOutput[destination + ACCUMULATOR_WORD_COUNT] =
      prefixInput[currentRow + ACCUMULATOR_WORD_COUNT] |
      prefixInput[precedingRow + ACCUMULATOR_WORD_COUNT];
  } else {
    for (var wordIndex = 0u; wordIndex < PREFIX_WORD_COUNT; wordIndex++) {
      prefixOutput[destination + wordIndex] = prefixInput[currentRow + wordIndex];
    }
  }
`
};

export const WINDOW_TOTAL_PUBLISH_WGSL = {
  declarations: /* wgsl */ `
${PREFIX_LAYOUT_WGSL}
${ACCUMULATOR_TYPE_WGSL}
${WINDOW_NULL_VALUE_WGSL}
${UINT64_WGSL}

fn roundWindowTotal(total: ptr<function, WindowTotal>) -> u32 {
  let signBit = (*total)[ACCUMULATOR_WORD_COUNT - 1u] & SIGN_BIT;
  if (signBit != 0u) {
    var carry = 1u;
    for (var wordIndex = 0u; wordIndex < ACCUMULATOR_WORD_COUNT; wordIndex++) {
      let word = (*total)[wordIndex];
      (*total)[wordIndex] = ~word + carry;
      carry = u32(word == 0u && carry != 0u);
    }
  }

  var highestBit = 0u;
  for (var wordLimit = ACCUMULATOR_WORD_COUNT; wordLimit > 0u; wordLimit--) {
    let wordIndex = wordLimit - 1u;
    let word = (*total)[wordIndex];
    if (word != 0u) {
      highestBit = 32u * wordIndex + firstLeadingBit(word);
      break;
    }
  }
  // One integer unit is one subnormal quantum. Subnormal results need no rounding.
  if (highestBit < 23u) { return signBit | (*total)[0u]; }
  if (highestBit >= 277u) { return signBit | 0x7f800000u; }

  let shift = highestBit - 23u;
  let wordIndex = shift / 32u;
  let wordPair = vec2u((*total)[wordIndex + 1u], (*total)[wordIndex]);
  var significand = shiftRightUint64(wordPair, shift % 32u).y;
  if (shift > 0u) {
    let guardPosition = shift - 1u;
    let guardWord = guardPosition / 32u;
    let guardBit = 1u << (guardPosition % 32u);
    let guard = ((*total)[guardWord] & guardBit) != 0u;
    var sticky = ((*total)[guardWord] & (guardBit - 1u)) != 0u;
    // contract-allow: single-invocation sticky bits occupy at most ten accumulator words.
    for (var lowerWord = 0u; lowerWord < guardWord; lowerWord++) {
      sticky = sticky || (*total)[lowerWord] != 0u;
    }
    significand += u32(guard && (sticky || (significand & 1u) != 0u));
  }
  if (significand == 0x1000000u) {
    highestBit++;
    significand >>= 1u;
  }
  // The exponent becomes 255 when a carry crosses the largest finite exponent.
  return signBit | ((highestBit - 22u) << 23u) | (significand & 0x7fffffu);
}
`,
  body: /* wgsl */ `
  let sourceRow = sortedRows[sortedRowsOffset + index];
  let partitionPosition = partitionPositions[partitionPositionsOffset + index];
  let peerPosition = peerPositions[peerPositionsOffset + index];
  rankOutput[rankOutputOffset + sourceRow] = partitionPosition - peerPosition + 1u;

  let prefixRow = prefixInputOffset + index * PREFIX_WORD_COUNT;
  var sumBits = NULL_VALUE_BITS;
  if (prefixInput[prefixRow + ACCUMULATOR_WORD_COUNT] != 0u) {
    // Initialize every limb directly before rounding dynamically indexes the array.
    var total = array<u32, ${PARTITION_WINDOW_ACCUMULATOR_WORD_COUNT}>(
      ${ACCUMULATOR_LOAD_EXPRESSIONS.join(',\n      ')}
    );
    sumBits = roundWindowTotal(&total);
  }
  sumOutput[sumOutputOffset + sourceRow] = sumBits;
  validityOutput[validityOutputOffset + 3u * sourceRow + 2u] = u32(isFiniteValueBits(sumBits));
`
};
