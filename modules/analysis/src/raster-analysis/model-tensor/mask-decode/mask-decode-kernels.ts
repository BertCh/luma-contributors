// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getConfidenceModelWGSL} from '../../prediction-confidence/prediction-confidence-wgsl';
import {GPU_MODEL_MASK_UNKNOWN_LABEL} from './mask-decode-parameters';

export function getMaskDecodeKernel(
  cellCount: number,
  classCount: number,
  topK: number,
  hasParameters: boolean,
  hasPredictionComplete: boolean
): {declarations: string; body: string} {
  return {
    declarations: /* wgsl */ `
${getConfidenceModelWGSL(cellCount, classCount, 1, true, {compensateLogitTail: true})}
const RANK_COUNT = ${topK}u;
const UNKNOWN_LABEL = ${GPU_MODEL_MASK_UNKNOWN_LABEL}u;

fn readClassLogit(cell: u32, classIndex: u32) -> f32 {
  return predictions[predictionsOffset + classIndex * CELL_COUNT + cell];
}
`,
    body: /* wgsl */ `
let threshold = ${hasParameters ? 'parameters[parametersOffset]' : '0.0'};
let validParameters = finite(threshold) && threshold >= 0.0 && threshold <= 1.0;
if (index == 0u) {
  complete[completeOffset] = u32(validParameters${hasPredictionComplete
    ? ' && predictionComplete[predictionCompleteOffset] == 1u'
    : ''});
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
    var position = retainedCount;
    for (; position > 0u; position--) {
      let previousClass = rankedClasses[position - 1u];
      if (score <= readClassLogit(index, previousClass)) { break; }
      if (position < RANK_COUNT) { rankedClasses[position] = previousClass; }
    }
    if (position < RANK_COUNT) { rankedClasses[position] = classIndex; }
    retainedCount = min(retainedCount + 1u, RANK_COUNT);
  }
  for (var rank = 0u; rank < RANK_COUNT; rank++) {
    let classIndex = rankedClasses[rank];
    let normalized = memberProbability(prediction.values[classIndex], prediction.exponentialTail);
    let probability = normalized.x + normalized.y;
    let address = rank * CELL_COUNT + index;
    topClassIds[topClassIdsOffset + address] = classIndex;
    topProbabilities[topProbabilitiesOffset + address] = probability;
    if (rank == 0u && probability >= threshold) { label = classIndex; }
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
