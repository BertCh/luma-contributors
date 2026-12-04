// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getBinarySearchWGSL} from '../../../analysis-core/kernels/binary-search-wgsl';
import {MAXIMUM_EPOCH_COUNT} from '../object-lineage-parameters';
import {GPU_OBJECT_LINEAGE_NO_ROW} from '../object-lineage-types';
import {
  GPU_OBJECT_LINEAGE_OBSERVATION,
  MINIMUM_NORMAL_LIKELIHOOD_BITS
} from './object-history-parameters';

export const HISTORY_KEY_WGSL = /* wgsl */ `
const NO_ROW: u32 = ${GPU_OBJECT_LINEAGE_NO_ROW}u;
// At most 262,144 observations × 64 ordinal epochs, distinct from the missing key.
const EPOCH_STRIDE: u32 = ${MAXIMUM_EPOCH_COUNT}u;
`;

export const PACK_HISTORY_KEYS_WGSL = /* wgsl */ `
  let objectId = historyObjectIds[historyObjectIdsOffset + index];
  let epoch = historyEpochs[historyEpochsOffset + index];
  historyKeys[historyKeysOffset + index] = select(
    objectId * EPOCH_STRIDE + epoch, NO_ROW, objectId == NO_ROW);`;

export const OBSERVATION_STATES_WGSL = /* wgsl */ `
const INVALID: u32 = ${GPU_OBJECT_LINEAGE_OBSERVATION.invalid}u;
const BEFORE_BIRTH: u32 = ${GPU_OBJECT_LINEAGE_OBSERVATION.beforeBirth}u;
const OCCLUDED: u32 = ${GPU_OBJECT_LINEAGE_OBSERVATION.occluded}u;
const MISSED: u32 = ${GPU_OBJECT_LINEAGE_OBSERVATION.missed}u;
const OBSERVED: u32 = ${GPU_OBJECT_LINEAGE_OBSERVATION.observed}u;
`;

export const CHANGE_EPOCH_PARAMETERS_WGSL = /* wgsl */ `
const ONE_PROBABILITY_WORD: u32 = 0x3f800000u;

// Unsigned words preserve nonnegative float32 order, including subnormals. Canonicalize -0.
fn getProbabilityWord(word: u32) -> u32 {
  return select(word, 0u, word == 0x80000000u);
}

fn getChangeEpochThresholds() -> vec2u {
  return vec2u(getProbabilityWord(parameters[parametersOffset]),
    getProbabilityWord(parameters[parametersOffset + 1u]));
}

fn areChangeEpochThresholdsValid(thresholds: vec2u) -> bool {
  return thresholds.y < thresholds.x && thresholds.x <= ONE_PROBABILITY_WORD;
}
`;

export const CHANGE_EPOCHS_WGSL = /* wgsl */ `
${OBSERVATION_STATES_WGSL}
${CHANGE_EPOCH_PARAMETERS_WGSL}
const NO_EPOCH: u32 = ${GPU_OBJECT_LINEAGE_NO_ROW}u;
`;

export function getChangeEpochsBody(
  epochCount: number,
  writeOnset: boolean,
  writeReversal: boolean
): string {
  return /* wgsl */ `
  let thresholds = getChangeEpochThresholds();
  var firstOnset = NO_EPOCH;
  var firstReversal = NO_EPOCH;
  if (areChangeEpochThresholdsValid(thresholds)) {
    let seriesStart = index * ${epochCount}u;
    for (var epoch = 0u; epoch < ${epochCount}u; epoch += 1u) {
      let slot = seriesStart + epoch;
      let state = observationStates[observationStatesOffset + slot];
      if ((state != OBSERVED && state != MISSED) || validity[validityOffset + slot] == 0u) {
        continue;
      }
      let change = getProbabilityWord(posterior[posteriorOffset + 4u * slot + 3u]);
      if (firstOnset == NO_EPOCH) {
        if (change >= thresholds.x) {
          firstOnset = epoch;
          ${writeReversal ? '' : 'break;'}
        }
      } else if (change <= thresholds.y) {
        firstReversal = epoch;
        break;
      }
    }
  }
  ${writeOnset ? 'onsetEpoch[onsetEpochOffset + index] = firstOnset;' : ''}
  ${writeReversal ? 'reversalEpoch[reversalEpochOffset + index] = firstReversal;' : ''}
`;
}

export const LOOKUP_HISTORY_WGSL = /* wgsl */ `
${HISTORY_KEY_WGSL}
${OBSERVATION_STATES_WGSL}

fn writeSlot(slot: u32, state: u32, observationRow: u32) {
  observationStates[observationStatesOffset + slot] = state;
  observationRows[observationRowsOffset + slot] = observationRow;
}
`;

export function getLookupHistoryBody(epochCount: number, observationCount: number): string {
  return /* wgsl */ `
  let objectId = objectIds[objectIdsOffset + index / ${epochCount}u];
  if (objectId >= ${observationCount}u) {
    writeSlot(index, INVALID, NO_ROW);
    return;
  }
  let key = objectId * EPOCH_STRIDE + index % ${epochCount}u;
  let position = lowerBoundHistoryKeys(0u, ${observationCount}u, key);
  let surveyed = coverageMask[coverageMaskOffset + index] != 0u;
  if (position < ${observationCount}u) {
    let nextKey = historyKeys[historyKeysOffset + position];
    if (nextKey == key) {
      if (surveyed) {
        writeSlot(index, OBSERVED, historyRows[historyRowsOffset + position]);
      } else {
        writeSlot(index, OCCLUDED, NO_ROW);
      }
      return;
    }
  }
  if (position > 0u && historyKeys[historyKeysOffset + position - 1u] / EPOCH_STRIDE == objectId) {
    writeSlot(index, select(OCCLUDED, MISSED, surveyed), NO_ROW);
    return;
  }
  if (position < ${observationCount}u &&
      historyKeys[historyKeysOffset + position] / EPOCH_STRIDE == objectId) {
    writeSlot(index, BEFORE_BIRTH, NO_ROW);
    return;
  }
  writeSlot(index, INVALID, NO_ROW);`;
}

export const SEARCH_HISTORY_WGSL = LOOKUP_HISTORY_WGSL + getBinarySearchWGSL('historyKeys');

export const WRITE_LIKELIHOODS_WGSL = /* wgsl */ `
const INVALID_LIKELIHOODS: vec3u = vec3u(0x7fc00000u);
const NEUTRAL_LIKELIHOODS: vec3u = vec3u(0x3f800000u);

fn writeLikelihoods(slot: u32, words: vec3u) {
  let destination = likelihoodsOffset + 3u * slot;
  likelihoods[destination] = words.x;
  likelihoods[destination + 1u] = words.y;
  likelihoods[destination + 2u] = words.z;
}
`;

export const COMBINE_LIKELIHOODS_WGSL = /* wgsl */ `
${HISTORY_KEY_WGSL}
${OBSERVATION_STATES_WGSL}
${WRITE_LIKELIHOODS_WGSL}

fn isZeroFactor(word: u32) -> bool {
  return (word & 0x7fffffffu) == 0u;
}

fn isProbability(word: u32) -> bool {
  return isZeroFactor(word) || word <= 0x3f800000u;
}

fn areProbabilities(words: vec3u) -> bool {
  return isProbability(words.x) && isProbability(words.y) && isProbability(words.z);
}

fn isSupportedProduct(first: u32, second: u32, product: u32) -> bool {
  // A zero input represents impossible evidence. Two positive inputs must not acquire
  // that meaning through floating-point underflow or flushing a subnormal product.
  return isZeroFactor(first) || isZeroFactor(second) ||
    (product >= ${MINIMUM_NORMAL_LIKELIHOOD_BITS}u && product <= 0x3f800000u);
}
`;

export function getCombineLikelihoodsBody(epochCount: number, observationCount: number): string {
  return /* wgsl */ `
  let state = observationStates[observationStatesOffset + index];
  if (state == BEFORE_BIRTH || state == OCCLUDED) {
    writeLikelihoods(index, NEUTRAL_LIKELIHOODS);
    return;
  }
  if (state == MISSED) {
    let address = missedLikelihoodsOffset + 3u * (index / ${epochCount}u);
    writeLikelihoods(index, vec3u(missedLikelihoods[address], missedLikelihoods[address + 1u],
      missedLikelihoods[address + 2u]));
    return;
  }
  let observationRow = observationRows[observationRowsOffset + index];
  if (state != OBSERVED || observationRow >= ${observationCount}u) {
    writeLikelihoods(index, INVALID_LIKELIHOODS);
    return;
  }
  let appearanceAddress = appearanceEvidenceOffset + 3u * index;
  let appearance = vec3u(appearanceEvidence[appearanceAddress],
    appearanceEvidence[appearanceAddress + 1u], appearanceEvidence[appearanceAddress + 2u]);
  if (semanticLabels[semanticLabelsOffset + index] == NO_ROW) {
    // The Bayesian contributor validates the original float32 words, including subnormals.
    writeLikelihoods(index, appearance);
    return;
  }
  let semanticAddress = semanticLikelihoodsOffset + 3u * observationRow;
  let semantics = vec3u(semanticLikelihoods[semanticAddress], semanticLikelihoods[semanticAddress + 1u],
    semanticLikelihoods[semanticAddress + 2u]);
  if (!areProbabilities(appearance) || !areProbabilities(semantics)) {
    writeLikelihoods(index, INVALID_LIKELIHOODS);
    return;
  }
  let product = bitcast<vec3u>(bitcast<vec3f>(appearance) * bitcast<vec3f>(semantics));
  let supported = isSupportedProduct(appearance.x, semantics.x, product.x) &&
    isSupportedProduct(appearance.y, semantics.y, product.y) &&
    isSupportedProduct(appearance.z, semantics.z, product.z);
  writeLikelihoods(index, select(INVALID_LIKELIHOODS, product, supported));`;
}
