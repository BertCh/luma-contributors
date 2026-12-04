// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {REPRESENTATION_ERROR_EXACT_WGSL} from '../representation-error/representation-error-exact-wgsl';
import {ANALYSIS_AWARE_CODEC_SCORE_WORD_COUNT} from './analysis-aware-codec-parameters';
import type {GPUAnalysisAwareCodecTask} from './gpu-analysis-aware-codec-selection';

const SCORE_LAYOUT_WGSL = /* wgsl */ `
const SCORE_WORD_COUNT: u32 = ${ANALYSIS_AWARE_CODEC_SCORE_WORD_COUNT}u;
const SCORED: u32 = 1u;
const WITHIN_TOLERANCE: u32 = 2u;
const LOSSY: u32 = 4u;
const VALID_TOLERANCE: u32 = 8u;
`;

/** Nonnegative error words sort by magnitude. Reduce the exact exceedance flags separately. */
export function getAnalysisAwareCompareWGSL(
  kind: GPUAnalysisAwareCodecTask['kind'],
  core?: NonNullable<GPUAnalysisAwareCodecTask['core']> & {gridWidth: number}
) {
  const statistic = kind === 'statistic';
  const valueIndex = core ? 'cellIndex' : 'index';
  const presenceDeclarations = statistic
    ? /* wgsl */ `${REPRESENTATION_ERROR_EXACT_WGSL}
fn isPresent(word: u32) -> bool { return (word & FLOAT32_MAGNITUDE) < FLOAT32_INFINITY_BITS; }
fn absoluteDifference(referenceWord: u32, decodedWord: u32) -> ExactErrorWords {
  let referenceValue = placeExactSample(decodeFloatSample(referenceWord));
  let decodedValue = placeExactSample(decodeFloatSample(decodedWord));
  var magnitude = addExactWords(referenceValue, negateExactWords(decodedValue));
  if (exactIsNegative(magnitude)) { magnitude = negateExactWords(magnitude); }
  return magnitude;
}`
    : /* wgsl */ `fn isPresent(word: u32) -> bool { return word != 0xffffffffu; }`;
  const mapCoreIndex = core
    ? /* wgsl */ `if (CORE_EMPTY != 0u) {
    included[includedOffset + index] = 0u;
    differences[differencesOffset + index] = 0u;
    ${statistic ? 'exceedsTolerance[exceedsToleranceOffset + index] = 0u;' : ''}
    return;
  }
  // The compact comparison row indexes the same full-grid cell in both task results.
  let cellIndex = CORE_START + (index / CORE_WIDTH) * GRID_WIDTH + index % CORE_WIDTH;
  `
    : '';
  return {
    declarations: core
      ? /* wgsl */ `${presenceDeclarations}
override GRID_WIDTH: u32;
override CORE_START: u32;
override CORE_WIDTH: u32;
override CORE_EMPTY: u32;`
      : presenceDeclarations,
    constants: core
      ? {
          GRID_WIDTH: core.gridWidth,
          CORE_START: core.row * core.gridWidth + core.column,
          CORE_WIDTH: Math.max(1, core.width),
          CORE_EMPTY: Number(core.width === 0 || core.height === 0)
        }
      : undefined,
    body: /* wgsl */ `
  ${mapCoreIndex}let referenceWord = referenceValues[referenceValuesOffset + ${valueIndex}];
  let decodedWord = decodedValues[decodedValuesOffset + ${valueIndex}];
  let referencePresent = referenceValidity[referenceValidityOffset + ${valueIndex}] != 0u && isPresent(referenceWord);
  let decodedPresent = decodedValidity[decodedValidityOffset + ${valueIndex}] != 0u && isPresent(decodedWord);
  included[includedOffset + index] = u32(referencePresent || decodedPresent);
  var difference = 0u;
  ${statistic ? 'var aboveTolerance = false;' : ''}
  if (referencePresent != decodedPresent) {
    difference = ${statistic ? 'FLOAT32_INFINITY_BITS' : '1u'};
    ${statistic ? 'aboveTolerance = true;' : ''}
  } else if (referencePresent && referenceWord != decodedWord) {
    ${
      statistic
        ? /* wgsl */ `
    let exactDifference = absoluteDifference(referenceWord, decodedWord);
    difference = roundExactMagnitude(exactDifference, findHighestExactBit(exactDifference), false);
    let toleranceMagnitude = tolerance[toleranceOffset] & FLOAT32_MAGNITUDE;
    if (toleranceMagnitude < FLOAT32_INFINITY_BITS) {
      let exactTolerance = placeExactSample(decodeFloatSample(toleranceMagnitude));
      aboveTolerance = exactMagnitudeIsAbove(exactDifference, exactTolerance);
    }`
        : 'difference = 1u;'
    }
  }
  ${statistic ? 'exceedsTolerance[exceedsToleranceOffset + index] = u32(aboveTolerance);' : ''}
  differences[differencesOffset + index] = difference;`
  };
}

export function getAnalysisAwareScoreWGSL(
  kind: GPUAnalysisAwareCodecTask['kind'],
  hasCodecCertificate: boolean
) {
  const classification = kind === 'classification';
  return {
    declarations: /* wgsl */ `${SCORE_LAYOUT_WGSL}
override CANDIDATE_INDEX: u32;
override ENCODED_BYTE_LENGTH: u32;
override IS_LOSSY: u32;
${classification ? REPRESENTATION_ERROR_EXACT_WGSL : ''}`,
    body: /* wgsl */ `
  let certificatesComplete = referenceComplete[referenceCompleteOffset] == 1u
    && decodedComplete[decodedCompleteOffset] == 1u${hasCodecCertificate ? '\n    && codecComplete[codecCompleteOffset] == 1u' : ''};
  let population = select(0u, reducedCount[reducedCountOffset], certificatesComplete);
  let rawTolerance = tolerance[toleranceOffset];
  let magnitude = rawTolerance & 0x7fffffffu;
  let toleranceValid = (magnitude == 0u || rawTolerance == magnitude) && magnitude < 0x7f800000u${classification ? ' && magnitude <= 0x3f800000u' : ''};
  var flags = select(0u, LOSSY, IS_LOSSY != 0u) | select(0u, VALID_TOLERANCE, toleranceValid);
  var errorWord = 0x7fc00000u;
  if (population != 0u) {
    let reduced = reducedError[reducedErrorOffset];
    ${
      classification
        ? /* wgsl */ `
    let numerator = placeExactSample(decodeIntegerSample(reduced, 0u));
    errorWord = encodeExactMean(numerator, population);
    var passes = false;
    if (toleranceValid) {
      // Test mismatches <= population * tolerance without rounding the binary32 product.
      let allowed = calibrateExactSample(decodeIntegerSample(population, 0u), magnitude, 0u);
      passes = !exactMagnitudeIsAbove(numerator, allowed);
    }`
        : /* wgsl */ `
    errorWord = reduced;
    let passes = anyExceedsTolerance[anyExceedsToleranceOffset] == 0u;`
    }
    flags |= SCORED;
    if (toleranceValid && passes) { flags |= WITHIN_TOLERANCE; }
  }
  let word = scoresOffset + CANDIDATE_INDEX * SCORE_WORD_COUNT;
  scores[word] = ENCODED_BYTE_LENGTH;
  scores[word + 1u] = errorWord;
  scores[word + 2u] = population;
  scores[word + 3u] = flags;`
  };
}

export const ANALYSIS_AWARE_CODEC_TABLE_WGSL = {
  declarations: SCORE_LAYOUT_WGSL,
  body: /* wgsl */ `
  let word = scoresOffset + index * SCORE_WORD_COUNT;
  let flags = scores[word + 3u];
  encodedByteLength[encodedByteLengthOffset + index] = scores[word];
  taskError[taskErrorOffset + index] = scores[word + 1u];
  count[countOffset + index] = scores[word + 2u];
  validity[validityOffset + index] = u32((flags & SCORED) != 0u);
  withinTolerance[withinToleranceOffset + index] = u32((flags & WITHIN_TOLERANCE) != 0u);`
};

export const ANALYSIS_AWARE_CODEC_SELECT_WGSL = {
  declarations: /* wgsl */ `${SCORE_LAYOUT_WGSL}\noverride CANDIDATE_LENGTH: u32;`,
  body: /* wgsl */ `
  var winner = 0xffffffffu;
  var minimumBytes = 0xffffffffu;
  var isApproximate = 0u;
  var isComplete = true;
  for (var candidateIndex = 0u; candidateIndex < CANDIDATE_LENGTH; candidateIndex++) {
    let word = scoresOffset + candidateIndex * SCORE_WORD_COUNT;
    let flags = scores[word + 3u];
    isComplete = isComplete && ((flags & (SCORED | VALID_TOLERANCE)) == (SCORED | VALID_TOLERANCE));
    let bytes = scores[word];
    if ((flags & WITHIN_TOLERANCE) != 0u && (winner == 0xffffffffu || bytes < minimumBytes)) {
      winner = candidateIndex;
      minimumBytes = bytes;
      isApproximate = u32((flags & LOSSY) != 0u);
    }
  }
  selectedIndex[selectedIndexOffset] = winner;
  complete[completeOffset] = u32(isComplete);
  validity[validityOffset] = u32(winner != 0xffffffffu);
  approximation[approximationOffset] = isApproximate;`
};
