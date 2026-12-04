// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateCapacity} from '../../analysis-core/kernels/gpu-contributor-utils';

export const FOREST_TRAINING_ID = 'forest-training';
export const FOREST_TRAINING_OPERATION = 'GPUForestTraining';
/** Bounds the supplied training population and the seeded index rejection probability. */
export const GPU_FOREST_TRAINING_MAXIMUM_ROW_COUNT = 1048576;
/** Bounds the number of dense histograms and the work of a node's feature selection. */
export const GPU_FOREST_TRAINING_MAXIMUM_FEATURE_COUNT = 32;
/** Bounds the prefix scan over bins in each node-feature invocation. */
export const GPU_FOREST_TRAINING_MAXIMUM_BIN_COUNT = 32;
/** Bounds the local class arrays and the node's probability vector. */
export const GPU_FOREST_TRAINING_MAXIMUM_OUTPUT_COUNT = 32;
/** Bounds both the dense frontier and the inference slots reserved for each fit. */
export const GPU_FOREST_TRAINING_MAXIMUM_TREE_COUNT = 64;
export const GPU_FOREST_TRAINING_MAXIMUM_DEPTH = 8;
/** With n <= 2048 draws, the Gini score numerator is <= n^3/4 and fits a uint32. */
export const GPU_FOREST_TRAINING_MAXIMUM_BOOTSTRAP_ROW_COUNT = 2048;
/** Bounds the reusable dense histogram at 16 MiB. */
export const GPU_FOREST_TRAINING_MAXIMUM_HISTOGRAM_WORD_COUNT = 4194304;
export const FOREST_TRAINING_WORKGROUP_SIZE = 64;
export const FOREST_TRAINING_CANDIDATE_STRIDE = 4;
export const FOREST_TRAINING_DRAW_STRIDE = 3;
export const FOREST_TRAINING_PROGRESS_LENGTH = 2;
export const FOREST_TRAINING_PARAMETER_LENGTH = 2;

/** Packs two uint32 Philox key words to upload to the trainer's parameters view. */
export function getGPUForestTrainingParameterValues(seed: number, scenario = 0): Uint32Array {
  validateCapacity(FOREST_TRAINING_ID, 'seed', seed, 0, 0xffffffff);
  validateCapacity(FOREST_TRAINING_ID, 'scenario', scenario, 0, 0xffffffff);
  return Uint32Array.of(seed, scenario);
}

/** The same tree-major frontier shape is used for clearing, tallying and selecting one depth. */
export function getForestTrainingLevels(shape: {
  maximumDepth: number;
  featureCount: number;
  binCount: number;
  outputCount: number;
  treeCount: number;
}) {
  const wordsPerFeature = (shape.binCount + 1) * shape.outputCount;
  return Array.from({length: shape.maximumDepth + 1}, (_, depth) => {
    const width = 2 ** depth;
    const terminal = depth === shape.maximumDepth;
    // A terminal node only needs class totals, obtainable from any one feature's histogram.
    const featureCount = terminal ? 1 : shape.featureCount;
    const nodeCount = width * shape.treeCount;
    return {
      start: width - 1,
      width,
      terminal,
      featureCount,
      nodeCount,
      histogramWordCount: nodeCount * featureCount * wordsPerFeature
    };
  });
}
