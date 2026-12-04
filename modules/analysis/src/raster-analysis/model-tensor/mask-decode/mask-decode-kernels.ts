// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getConfidenceModelWGSL} from '../../prediction-confidence/prediction-confidence-wgsl';
import {GPU_MODEL_MASK_UNKNOWN_LABEL} from './mask-decode-parameters';
import {MISSING_MEAN_LOGIT_SEPARATOR_WGSL} from './mask-mean-logits';

export function getMaskDecodeKernel(
  cellCount: number,
  classCount: number,
  topK: number,
  hasParameters: boolean,
  hasPredictionComplete: boolean,
  hasNearestClassMean = false
): {declarations: string; body: string} {
  return {
    declarations: /* wgsl */ `
${getConfidenceModelWGSL(cellCount, classCount, 1, true, {compensateLogitTail: true})}
const RANK_COUNT = ${topK}u;
const UNKNOWN_LABEL = ${GPU_MODEL_MASK_UNKNOWN_LABEL}u;

fn readClassLogit(cell: u32, classIndex: u32) -> f32 {
  return predictions[predictionsOffset + classIndex * CELL_COUNT + cell];
}${
      hasNearestClassMean
        ? `
fn maskClassProbability(value: f32, tail: f32, rank: u32) -> f32 {
  if (rank == 0u && tail <= 0x1p-16f) {
    // Write 1/(1+tail) as 1-tail/(1+tail) near one. Keep the denominator residual in
    // the small deficit, where correction is possible before rounding the probability.
    let denominator = 1.0 + tail;
    let residual = getAdditionRoundingError(1.0, tail, denominator);
    let deficit = tail / denominator;
    // The residual is within one denominator ULP. Its squared relative contribution is below f32 precision.
    let correctedDeficit = deficit - deficit * (residual / denominator);
    // Below one the spacing is 2^-24. Round the deficit to that grid directly so
    // a compiler cannot simplify the complement back into the rounded reciprocal.
    let stepsBelowOne = u32(round(correctedDeficit * 0x1p24f));
    return bitcast<f32>(0x3f800000u - stepsBelowOne);
  }
  let normalized = memberProbability(value, tail);
  return normalized.x + normalized.y;
}
`
        : ''
    }
`,
    body: /* wgsl */ `
let threshold = ${hasParameters ? 'parameters[parametersOffset]' : '0.0'};
let validParameters = finite(threshold) && threshold >= 0.0 && threshold <= 1.0;
if (index == 0u) {
  complete[completeOffset] = u32(validParameters${
    hasPredictionComplete ? ' && predictionComplete[predictionCompleteOffset] == 1u' : ''
  });
}

// Raster mapping writes NaN in every plane when the mapped pixel is unavailable.
let prediction = loadMember(index, 0u, 1.0);
var label = UNKNOWN_LABEL;
if (validParameters && prediction.valid) {
  var rankedClasses: array<u32, RANK_COUNT>;
  var retainedCount = 0u;
  for (var classIndex = 0u; classIndex < CLASS_COUNT; classIndex++) {
    // Use the original logits. Finite unequal scores can have equal rounded probabilities.
    let score = readClassLogit(index, classIndex);
    ${hasNearestClassMean ? `if (score < ${MISSING_MEAN_LOGIT_SEPARATOR_WGSL}) { continue; }` : ''}
    var position = retainedCount;
    for (; position > 0u; position--) {
      let previousClass = rankedClasses[position - 1u];
      if (score <= readClassLogit(index, previousClass)) { break; }
      if (position < RANK_COUNT) { rankedClasses[position] = previousClass; }
    }
    if (position < RANK_COUNT) { rankedClasses[position] = classIndex; }
    retainedCount = min(retainedCount + 1u, RANK_COUNT);
  }
  for (var rank = 0u; rank < ${hasNearestClassMean ? 'retainedCount' : 'RANK_COUNT'}; rank++) {
    let classIndex = rankedClasses[rank];
    ${
      hasNearestClassMean
        ? 'let probability = maskClassProbability(prediction.values[classIndex], prediction.exponentialTail, rank);'
        : `let normalized = memberProbability(prediction.values[classIndex], prediction.exponentialTail);
    let probability = normalized.x + normalized.y;`
    }
    let address = rank * CELL_COUNT + index;
    topClassIds[topClassIdsOffset + address] = classIndex;
    topProbabilities[topProbabilitiesOffset + address] = probability;
    if (rank == 0u && probability >= threshold) { label = classIndex; }
  }${
    hasNearestClassMean
      ? `
  for (var rank = retainedCount; rank < RANK_COUNT; rank++) {
    let address = rank * CELL_COUNT + index;
    topClassIds[topClassIdsOffset + address] = UNKNOWN_LABEL;
    topProbabilities[topProbabilitiesOffset + address] = missing();
  }`
      : ''
  }
} else {
  for (var rank = 0u; rank < RANK_COUNT; rank++) {
    let address = rank * CELL_COUNT + index;
    topClassIds[topClassIdsOffset + address] = UNKNOWN_LABEL;
    topProbabilities[topProbabilitiesOffset + address] = missing();
  }
}
classIds[classIdsOffset + index] = label;
validity[validityOffset + index] = u32(label != UNKNOWN_LABEL);
`
  };
}
