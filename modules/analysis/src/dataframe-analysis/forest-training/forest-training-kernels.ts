// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {PHILOX_PURPOSES, PHILOX_WGSL} from '../../analysis-core/kernels/philox-random';
import {UINT64_WGSL} from '../../analysis-core/kernels/uint64-wgsl';
import {
  GPU_FOREST_INFERENCE_NODE_STRIDE,
  GPU_FOREST_INFERENCE_TREE_STRIDE
} from '../forest-inference/forest-inference-parameters';
import {
  FOREST_TRAINING_CANDIDATE_STRIDE,
  FOREST_TRAINING_DRAW_STRIDE
} from './forest-training-parameters';

export const FOREST_TRAINING_LAYOUT_WGSL = /* wgsl */ `
const MISSING: u32 = 0xffffffffu;
const NODE_WORDS: u32 = ${GPU_FOREST_INFERENCE_NODE_STRIDE}u;
const TREE_WORDS: u32 = ${GPU_FOREST_INFERENCE_TREE_STRIDE}u;
const DRAW_WORDS: u32 = ${FOREST_TRAINING_DRAW_STRIDE}u;
const CANDIDATE_WORDS: u32 = ${FOREST_TRAINING_CANDIDATE_STRIDE}u;
`;

export const INITIALIZE_FOREST_WGSL = /* wgsl */ `
  let nodeBase = nodesOffset + index * NODE_WORDS;
  nodes[nodeBase] = MISSING;
  nodes[nodeBase + 1u] = MISSING;
  nodes[nodeBase + 2u] = MISSING;
  nodes[nodeBase + 3u] = 0u;
  nodes[nodeBase + 4u] = 0u;
  nodes[nodeBase + 5u] = index % SLOTS_PER_TREE;
  for (var classIndex = 0u; classIndex < OUTPUT_COUNT; classIndex++) {
    leafValues[leafValuesOffset + index * OUTPUT_COUNT + classIndex] = 0.0;
  }
  if (index < TREE_COUNT) {
    let treeBase = treesOffset + index * TREE_WORDS;
    trees[treeBase] = index * SLOTS_PER_TREE;
    trees[treeBase + 1u] = (index + 1u) * SLOTS_PER_TREE;
    trees[treeBase + 2u] = bitcast<u32>(1.0 / f32(TREE_COUNT));
    trees[treeBase + 3u] = 0u;
  }
`;

/** Forest-specific Philox stream with draw, tree and retry as its address. */
export function getSeededBootstrapDeclarations(): string {
  // The low word of a 32x32 product rejects the short residue interval (2^32 mod rowCount).
  // At <= 2^20 rows, rejection probability is < 2^-12 per word. Propagate exhaustion after
  // eight attempts instead of biasing the accepted distribution with a modulo fallback.
  return /* wgsl */ `${PHILOX_WGSL}
fn getBootstrapRow(drawIndex: u32, treeIndex: u32) -> u32 {
  let key = vec2<u32>(seedWords[seedWordsOffset], seedWords[seedWordsOffset + 1u]);
  for (var blockIndex = 0u; blockIndex < 2u; blockIndex++) {
    let randomWords = philox4x32(
      vec4<u32>(drawIndex, treeIndex, blockIndex, ${PHILOX_PURPOSES.forestBootstrap.id}u), key
    );
    for (var lane = 0u; lane < 4u; lane++) {
      let row = philoxBelow(randomWords[lane], ROW_COUNT);
      if (row < ROW_COUNT) { return row; }
    }
  }
  return MISSING;
}
`;
}

export function getPrepareDrawsWGSL(explicitBootstrapRows: boolean): string {
  const row = explicitBootstrapRows
    ? 'bootstrapRows[bootstrapRowsOffset + index]'
    : 'getBootstrapRow(index % BOOTSTRAP_ROW_COUNT, index / BOOTSTRAP_ROW_COUNT)';
  return /* wgsl */ `
  let drawBase = drawsOffset + index * DRAW_WORDS;
  let sourceRow = ${row};
  var classIndex = MISSING;
  if (sourceRow < ROW_COUNT) {
    classIndex = labels[labelsOffset + sourceRow];
  }
  let usable = classIndex < OUTPUT_COUNT;
  draws[drawBase] = sourceRow;
  draws[drawBase + 1u] = classIndex;
  draws[drawBase + 2u] = select(MISSING, 0u, usable);
  if (!usable) {
    atomicAdd(&progress[progressOffset], 1u);
    let treeIndex = index / BOOTSTRAP_ROW_COUNT;
    // Empty the range so inference rejects it before loading a node or doing score arithmetic.
    // All rejected draws of the same tree store the same root.
    atomicStore(&trees[treesOffset + treeIndex * TREE_WORDS + 1u], treeIndex * SLOTS_PER_TREE);
  }
`;
}

export const TALLY_FOREST_HISTOGRAM_WGSL = /* wgsl */ `
  let drawIndex = index / LEVEL_FEATURE_COUNT;
  let drawBase = drawsOffset + drawIndex * DRAW_WORDS;
  let localNode = draws[drawBase + 2u];
  // Invalid or stopped draws never touch the source features or histogram.
  if (localNode == MISSING) { return; }
  let sourceRow = draws[drawBase];
  let classIndex = draws[drawBase + 1u];
  let featureIndex = index % LEVEL_FEATURE_COUNT;
  let treeIndex = drawIndex / BOOTSTRAP_ROW_COUNT;
  let frontierNode = treeIndex * LEVEL_WIDTH + localNode - LEVEL_START;
  let featureBin = min(bins[binsOffset + featureIndex * ROW_COUNT + sourceRow], BIN_COUNT);
  let featureBase = (frontierNode * LEVEL_FEATURE_COUNT + featureIndex) * WORDS_PER_FEATURE;
  atomicAdd(&histogram[histogramOffset + featureBase + featureBin * OUTPUT_COUNT + classIndex], 1u);
`;

export const COMPARE_FOREST_SPLITS_WGSL = /* wgsl */ `
${UINT64_WGSL}
fn betterSplit(numerator: u32, denominator: u32, bestNumerator: u32, bestDenominator: u32) -> bool {
  return isLessUint64(
    multiplyUint32Wide(bestNumerator, denominator),
    multiplyUint32Wide(numerator, bestDenominator)
  );
}
`;

export const FOREST_CLASS_TOTAL_WGSL = /* wgsl */ `
fn readForestClassTotal(featureBase: u32, classIndex: u32) -> u32 {
  var total = 0u;
  for (var binIndex = 0u; binIndex <= BIN_COUNT; binIndex++) {
    total += histogram[featureBase + binIndex * OUTPUT_COUNT + classIndex];
  }
  return total;
}
`;

export const EVALUATE_FOREST_SPLITS_WGSL = /* wgsl */ `
  let candidateBase = candidatesOffset + index * CANDIDATE_WORDS;
  candidates[candidateBase] = 0u;
  candidates[candidateBase + 1u] = 1u;
  candidates[candidateBase + 2u] = 0u;
  candidates[candidateBase + 3u] = 0u;

  let featureBase = histogramOffset + index * WORDS_PER_FEATURE;
  let missingBase = featureBase + BIN_COUNT * OUTPUT_COUNT;
  // The histogram binding length is a runtime value. Limit the local table fill to the
  // classes with a complete histogram, including the last (missing) bin.
  let classLimit = min(OUTPUT_COUNT, arrayLength(&histogram) - missingBase);
  var totalByClass: array<u32, OUTPUT_COUNT>;
  var presentPrefix: array<u32, OUTPUT_COUNT>;
  var total = 0u;
  var parentSquares = 0u;
  for (var classIndex = 0u; classIndex < classLimit; classIndex++) {
    let classCount = readForestClassTotal(featureBase, classIndex);
    totalByClass[classIndex] = classCount;
    total += classCount;
    parentSquares += classCount * classCount;
  }
  // Covers empty and pure nodes. WGSL zero-initializes the local prefix.
  if (parentSquares == total * total) { return; }

  var bestNumerator = 0u;
  var bestDenominator = 1u;
  var bestBin = 0u;
  var bestMissingLeft = 0u;
  for (var binIndex = 0u; binIndex < BIN_COUNT; binIndex++) {
    for (var classIndex = 0u; classIndex < classLimit; classIndex++) {
      presentPrefix[classIndex] += histogram[featureBase + binIndex * OUTPUT_COUNT + classIndex];
    }
    // The last bin can split present versus missing; empty children are always rejected.
    for (var missingLeft = 0u; missingLeft < 2u; missingLeft++) {
      var leftTotal = 0u;
      var leftSquares = 0u;
      var rightSquares = 0u;
      for (var classIndex = 0u; classIndex < classLimit; classIndex++) {
        let left = presentPrefix[classIndex] + missingLeft * histogram[missingBase + classIndex];
        let right = totalByClass[classIndex] - left;
        leftTotal += left;
        leftSquares += left * left;
        rightSquares += right * right;
      }
      let rightTotal = total - leftTotal;
      if (leftTotal == 0u || rightTotal == 0u) { continue; }
      // Weighted child purity: sum(leftClass^2)/leftTotal + sum(rightClass^2)/rightTotal.
      // Its numerator is <= total*leftTotal*rightTotal <= total^3/4. Denominator <= total^2/4.
      let numerator = leftSquares * rightTotal + rightSquares * leftTotal;
      let denominator = leftTotal * rightTotal;
      let positiveGain = isLessUint64(
        multiplyUint32Wide(parentSquares, denominator),
        multiplyUint32Wide(numerator, total)
      );
      if (positiveGain && betterSplit(numerator, denominator, bestNumerator, bestDenominator)) {
        bestNumerator = numerator;
        bestDenominator = denominator;
        bestBin = binIndex;
        bestMissingLeft = missingLeft;
      }
    }
  }
  candidates[candidateBase] = bestNumerator;
  candidates[candidateBase + 1u] = bestDenominator;
  candidates[candidateBase + 2u] = bestBin;
  candidates[candidateBase + 3u] = bestMissingLeft;
`;

const CHOOSE_FOREST_SPLIT_WGSL = /* wgsl */ `
  var bestNumerator = 0u;
  var bestDenominator = 1u;
  var bestFeature = 0u;
  var bestBin = 0u;
  var bestMissingLeft = 0u;
  for (var featureIndex = 0u; featureIndex < LEVEL_FEATURE_COUNT; featureIndex++) {
    let candidateBase = candidatesOffset + (index * LEVEL_FEATURE_COUNT + featureIndex) * CANDIDATE_WORDS;
    let numerator = candidates[candidateBase];
    let denominator = candidates[candidateBase + 1u];
    if (betterSplit(numerator, denominator, bestNumerator, bestDenominator)) {
      bestNumerator = numerator;
      bestDenominator = denominator;
      bestFeature = featureIndex;
      bestBin = candidates[candidateBase + 2u];
      bestMissingLeft = candidates[candidateBase + 3u];
    }
  }
  if (bestNumerator != 0u) {
    let nodeBase = nodesOffset + globalNode * NODE_WORDS;
    let leftChild = treeBase + 2u * localNode + 1u;
    nodes[nodeBase] = bestFeature;
    nodes[nodeBase + 1u] = leftChild;
    nodes[nodeBase + 2u] = leftChild + 1u;
    nodes[nodeBase + 3u] = bitcast<u32>(f32(bestBin));
    nodes[nodeBase + 4u] = 2u | bestMissingLeft;
    nodes[nodeBase + 5u] = MISSING;
    atomicStore(&progress[progressOffset + 1u], 1u);
    return;
  }
`;

export function getFinalizeForestLevelWGSL(terminal: boolean): string {
  return /* wgsl */ `
  let localNode = LEVEL_START + index % LEVEL_WIDTH;
  let treeBase = (index / LEVEL_WIDTH) * SLOTS_PER_TREE;
  let globalNode = treeBase + localNode;
  ${terminal ? '' : CHOOSE_FOREST_SPLIT_WGSL}
  let featureBase = histogramOffset + index * LEVEL_FEATURE_COUNT * WORDS_PER_FEATURE;
  var total = 0u;
  for (var classIndex = 0u; classIndex < OUTPUT_COUNT; classIndex++) {
    total += readForestClassTotal(featureBase, classIndex);
  }
  if (total == 0u) { return; }
  let leafBase = leafValuesOffset + globalNode * OUTPUT_COUNT;
  for (var classIndex = 0u; classIndex < OUTPUT_COUNT; classIndex++) {
    leafValues[leafBase + classIndex] = f32(readForestClassTotal(featureBase, classIndex)) / f32(total);
  }
`;
}

export const ROUTE_FOREST_DRAWS_WGSL = /* wgsl */ `
  let drawBase = drawsOffset + index * DRAW_WORDS;
  let localNode = draws[drawBase + 2u];
  if (localNode == MISSING) { return; }
  let treeBase = (index / BOOTSTRAP_ROW_COUNT) * SLOTS_PER_TREE;
  let nodeBase = nodesOffset + (treeBase + localNode) * NODE_WORDS;
  let featureIndex = nodes[nodeBase];
  if (featureIndex == MISSING) {
    draws[drawBase + 2u] = MISSING;
    return;
  }
  let sourceRow = draws[drawBase];
  let featureBin = bins[binsOffset + featureIndex * ROW_COUNT + sourceRow];
  let threshold = u32(bitcast<f32>(nodes[nodeBase + 3u]));
  let missingLeft = (nodes[nodeBase + 4u] & 1u) != 0u;
  let goLeft = select(featureBin <= threshold, missingLeft, featureBin >= BIN_COUNT);
  let child = nodes[nodeBase + select(2u, 1u, goLeft)];
  draws[drawBase + 2u] = child - treeBase;
`;

export const PUBLISH_FOREST_STATUS_WGSL = /* wgsl */ `
  let rejected = progress[progressOffset];
  complete[completeOffset] = select(0u, 1u, rejected == 0u);
  invalidCount[invalidCountOffset] = rejected;
  inferenceParameters[inferenceParametersOffset] = 1.0;
  for (var classIndex = 0u; classIndex < OUTPUT_COUNT; classIndex++) {
    inferenceParameters[inferenceParametersOffset + 1u + classIndex] = 0.0;
  }
`;
