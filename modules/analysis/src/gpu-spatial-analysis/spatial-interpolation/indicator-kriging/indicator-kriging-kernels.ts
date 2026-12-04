// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export function getIndicatorKrigingEncodeWGSL(hasMask: boolean): string {
  return /* wgsl */ `
let observationBits = values[valuesOffset + index];
let threshold = parameters[parametersOffset + THRESHOLD_INDEX];
// Check the storage word before floating-point operations can flush a subnormal to zero.
let magnitudeBits = observationBits & 0x7fffffffu;
let zeroOrNormal = magnitudeBits == 0u || magnitudeBits >= 0x00800000u;
let usable = zeroOrNormal && isFiniteValueBits(observationBits)${hasMask ? ' && mask[maskOffset + index] != 0u' : ''};
let observationWord = observationsOffset + 4u * index;
observations[observationWord] = select(0.0, 1.0, usable && bitcast<f32>(observationBits) <= threshold);
observations[observationWord + 1u] = 0.0;
observations[observationWord + 2u] = 0.0;
observations[observationWord + 3u] = select(0.0, 1.0, usable);
`;
}

export const INDICATOR_KRIGING_COLLECT_WGSL = /* wgsl */ `
let outputIndex = index * THRESHOLD_COUNT + THRESHOLD_INDEX;
let prediction = predictions[predictionsOffset + 4u * index];
let valid = solveStatus[solveStatusOffset + index] == 0u && isFiniteValue(prediction);
rawProbabilities[rawProbabilitiesOffset + outputIndex] = select(getNaN(), prediction, valid);
validity[validityOffset + outputIndex] = select(0u, 1u, valid);
`;

/** One invocation owns a query's bounded lane array. Equal encoded thresholds form one group. */
export const INDICATOR_KRIGING_PROJECT_WGSL = /* wgsl */ `
let queryStart = index * THRESHOLD_COUNT;
var blockSums: array<f32, THRESHOLD_COUNT>;
var blockSizes: array<u32, THRESHOLD_COUNT>;
var groupCount = 0u;
var previousThreshold = 0.0;
for (var lane = 0u; lane < THRESHOLD_COUNT; lane++) {
  if (validity[validityOffset + queryStart + lane] == 0u) { continue; }
  let threshold = parameters[parametersOffset + lane];
  // Power-of-two scale keeps the sum of up to 15 finite float32 predictions representable.
  let scaledProbability = rawProbabilities[rawProbabilitiesOffset + queryStart + lane] * 0.0625;
  if (groupCount > 0u && threshold == previousThreshold) {
    blockSums[groupCount - 1u] += scaledProbability;
    blockSizes[groupCount - 1u] += 1u;
  } else {
    blockSums[groupCount] = scaledProbability;
    blockSizes[groupCount] = 1u;
    groupCount += 1u;
    previousThreshold = threshold;
  }
}

// Pool adjacent violators only after complete tied groups have been formed. Each lane has
// unit weight, so group and merged weights are the numbers of valid lanes they contain.
var blockCount = 0u;
for (var groupIndex = 0u; groupIndex < groupCount; groupIndex++) {
  let groupSum = blockSums[groupIndex];
  let groupSize = blockSizes[groupIndex];
  blockSums[blockCount] = groupSum;
  blockSizes[blockCount] = groupSize;
  blockCount += 1u;
  for (var merge = 0u; merge < THRESHOLD_COUNT && blockCount > 1u; merge++) {
    let rightBlock = blockCount - 1u;
    let leftBlock = rightBlock - 1u;
    let leftMean = blockSums[leftBlock] / f32(blockSizes[leftBlock]);
    let rightMean = blockSums[rightBlock] / f32(blockSizes[rightBlock]);
    if (leftMean <= rightMean) { break; }
    blockSums[leftBlock] += blockSums[rightBlock];
    blockSizes[leftBlock] += blockSizes[rightBlock];
    blockCount -= 1u;
  }
}

// Clamp the fitted means after pooling to obtain the box-constrained projection.
var blockIndex = 0u;
var laneInBlock = 0u;
for (var lane = 0u; lane < THRESHOLD_COUNT; lane++) {
  let outputIndex = queryStart + lane;
  var probability = getNaN();
  if (validity[validityOffset + outputIndex] != 0u) {
    let blockMean = blockSums[blockIndex] / f32(blockSizes[blockIndex]);
    probability = clamp(blockMean, 0.0, 0.0625) * 16.0;
    laneInBlock += 1u;
    if (laneInBlock == blockSizes[blockIndex]) {
      blockIndex += 1u;
      laneInBlock = 0u;
    }
  }
  values[valuesOffset + outputIndex] = probability;
}
`;

export const INDICATOR_KRIGING_EMPTY_WGSL = /* wgsl */ `
rawProbabilities[rawProbabilitiesOffset + index] = getNaN();
values[valuesOffset + index] = getNaN();
validity[validityOffset + index] = 0u;
`;
