// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUDenseNetworkLayer,
  GPUDenseNetworkLayout
} from '../../analysis-core/dense-network/index';
import {
  DENSE_NETWORK_GRADIENT_PARTIAL_WORDS,
  getDenseNetworkControlCount,
  planDenseNetworkLayout
} from '../../analysis-core/dense-network/dense-network-parameters';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  GPU_FITTING_MAXIMUM_BINDING_BYTES,
  GPU_FITTING_MAXIMUM_WORK
} from '../../analysis-core/kernels/fitting-utils';
import {GPU_FITTING_GRADIENT_TILE_ROWS} from '../../analysis-core/kernels/gpu-fitting-gradient-sums';
import {
  validateCapacity,
  validateMaximumCount,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {getAutomaticWGSLKernelWorkgroupSize} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {MAXIMUM_RASTER_EMBEDDING_DIMENSIONS} from '../raster-embeddings/raster-embedding-common';
import {MAXIMUM_RASTER_EMBEDDING_PROBE_CLASS_COUNT} from '../raster-embeddings/gpu-raster-embedding-linear-probe';

export const RASTER_EMBEDDING_HEAD_ID = 'raster-embedding-head';
/** Bounds the number of pointwise predictions per raster tile. Binding limits apply separately. */
export const MAXIMUM_RASTER_EMBEDDING_HEAD_PIXEL_COUNT = 1_048_576;
/** Keeps a full labelled batch and its fixed-order gradient partials bounded. */
export const MAXIMUM_RASTER_EMBEDDING_HEAD_LABEL_COUNT = 4096;
/** A round has two dense passes, loss and Adam nodes. This bounds encode and compile work. */
export const MAXIMUM_RASTER_EMBEDDING_HEAD_ITERATIONS = 64;
const MAXIMUM_HIDDEN_LAYER_COUNT = 2;
const MAXIMUM_HIDDEN_WIDTH = 64;
/** Published GPUReduction reads up to 256 rows per workgroup. */
const REDUCTION_TILE_ROWS = 256;
// Includes intermediate predictions, products, and probability scratch, before lifetime reuse.
const MAXIMUM_INFERENCE_SCRATCH_BYTES = 256 * 1024 * 1024;

export type GPURasterEmbeddingHeadModel = Readonly<{
  dimensions: number;
  /** Empty or omitted for a linear model, otherwise one or two ReLU widths. */
  hiddenWidths?: readonly number[];
}> &
  (
    | Readonly<{kind: 'classification'; classCount: number}>
    | Readonly<{kind: 'regression'; bandCount: number}>
  );

/** Returns the shared dense layout for the head, including packed weight and bias offsets. */
export function getGPURasterEmbeddingHeadLayout(
  model: GPURasterEmbeddingHeadModel
): GPUDenseNetworkLayout {
  return planRasterEmbeddingHead(RASTER_EMBEDDING_HEAD_ID, model).layout;
}

export function planRasterEmbeddingHead(id: string, model: GPURasterEmbeddingHeadModel) {
  validateRequirement(id, Boolean(model), 'model must supply dimensions and kind');
  const {dimensions, hiddenWidths, kind} = captureConstructionFields(model, [
    'dimensions',
    'hiddenWidths',
    'kind'
  ]);
  validateCapacity(id, 'model.dimensions', dimensions, 1, MAXIMUM_RASTER_EMBEDDING_DIMENSIONS);
  validateRequirement(
    id,
    kind === 'classification' || kind === 'regression',
    'model.kind must be classification or regression'
  );
  const outputWidth =
    kind === 'classification'
      ? (model as Extract<GPURasterEmbeddingHeadModel, {kind: 'classification'}>).classCount
      : (model as Extract<GPURasterEmbeddingHeadModel, {kind: 'regression'}>).bandCount;
  validateCapacity(
    id,
    kind === 'classification' ? 'model.classCount' : 'model.bandCount',
    outputWidth,
    1,
    MAXIMUM_RASTER_EMBEDDING_PROBE_CLASS_COUNT
  );
  validateRequirement(
    id,
    hiddenWidths === undefined || Array.isArray(hiddenWidths),
    'model.hiddenWidths must be an array of zero to two widths when supplied'
  );
  const capturedWidths = Array.from(hiddenWidths ?? []);
  validateCapacity(
    id,
    'model.hiddenWidths.length',
    capturedWidths.length,
    0,
    MAXIMUM_HIDDEN_LAYER_COUNT
  );
  const layers: GPUDenseNetworkLayer[] = capturedWidths.map((width, index) => {
    validateCapacity(id, `model.hiddenWidths[${index}]`, width, 1, MAXIMUM_HIDDEN_WIDTH);
    return Object.freeze({width, activation: 'relu'});
  });
  layers.push(Object.freeze({width: outputWidth, activation: 'identity'}));
  const layout = planDenseNetworkLayout(id, dimensions, layers);
  return Object.freeze({kind, layers: Object.freeze(layers), layout});
}

export type RasterEmbeddingHeadPlan = ReturnType<typeof planRasterEmbeddingHead>;

export function getEmbeddingHeadInferenceBudget(
  id: string,
  plan: RasterEmbeddingHeadPlan,
  pixelCount: number
) {
  const {kind, layout, layers} = plan;
  const products = layout.layers.reduce(
    (total, layer) => total + layer.inputWidth * layer.width,
    0
  );
  validateMaximumCount(
    id,
    'inference multiplyAccumulateCount',
    pixelCount * products,
    GPU_FITTING_MAXIMUM_WORK
  );
  const channelSum = layers.reduce((total, layer) => total + layer.width, 0);
  const controlWords = getDenseNetworkControlCount(layers.length);
  const scratchWords =
    pixelCount * (2 * channelSum + (kind === 'classification' ? layout.outputWidth : 0)) +
    controlWords +
    1;
  const largestScratchWords = Math.max(
    controlWords,
    pixelCount * Math.max(...layers.map(layer => layer.width))
  );
  validateMaximumCount(
    id,
    'inference scratch binding byteLength',
    largestScratchWords * 4,
    GPU_FITTING_MAXIMUM_BINDING_BYTES
  );
  validateMaximumCount(
    id,
    'inference scratchByteLength',
    scratchWords * 4,
    MAXIMUM_INFERENCE_SCRATCH_BYTES
  );
  return {
    largestScratchWords,
    maximumGatedWorkgroupCount: 0,
    // Model certificate (2), controls, dense certificate (2), resolve and the band copies.
    estimatedCommandNodeCount: 6 + 2 * layers.length + layout.outputWidth
  };
}

export function getEmbeddingHeadFitBudget(
  id: string,
  plan: RasterEmbeddingHeadPlan,
  rowCount: number,
  maximumIterations: number
) {
  const {layout, layers} = plan;
  const products = layout.layers.reduce(
    (total, layer) => total + layer.inputWidth * layer.width,
    0
  );
  validateMaximumCount(
    id,
    'fit multiplyAccumulateCount',
    rowCount * products * (4 * maximumIterations + 1),
    GPU_FITTING_MAXIMUM_WORK
  );
  const tileCount = Math.ceil(rowCount / GPU_FITTING_GRADIENT_TILE_ROWS);
  const treeDepth = Math.ceil(Math.log2(tileCount));
  const maximumChannelWidth = Math.max(layout.inputWidth, ...layers.map(layer => layer.width));
  const maximumGradientTerms = Math.max(
    ...layout.layers.map(layer => layer.width * (layer.inputWidth + 1))
  );
  const largestElementDispatch = Math.max(
    rowCount * maximumChannelWidth,
    tileCount * maximumGradientTerms
  );
  // The current published GPUMatMul uses 16 by 16 output tiles.
  const matrixTileSide = 16;
  const maximumGatedWorkgroupCount = Math.max(
    Math.ceil(rowCount / matrixTileSide) * Math.ceil(maximumChannelWidth / matrixTileSide),
    Math.ceil(largestElementDispatch / getAutomaticWGSLKernelWorkgroupSize(largestElementDispatch))
  );
  const perRound = 2 + 2 * layers.length + 1 + (1 + treeDepth) + 1;
  const backward = 2 + 2 * layers.length + layers.length * (3 + treeDepth) + layers.length - 1;
  const roundDispatchSlots = maximumIterations > 0 ? perRound + backward + 3 : perRound + 1;
  const dispatchBankWords = 3 * roundDispatchSlots * Math.ceil((maximumIterations + 1) / 2);
  const reductionLevels = rowCount > REDUCTION_TILE_ROWS ? 2 : 1;
  return {
    largestScratchWords: Math.max(
      rowCount * maximumChannelWidth,
      layout.parameterCount,
      tileCount * DENSE_NETWORK_GRADIENT_PARTIAL_WORDS * maximumGradientTerms,
      dispatchBankWords
    ),
    maximumGatedWorkgroupCount,
    // Count and representative reductions each use up to two 256-row levels and a finalize pass.
    // The remaining fixed passes reset state, gather/prepare rows, initialize gates, and publish.
    // Each update adds backpropagation, two finite checks, Adam control/update, and a gate update.
    estimatedCommandNodeCount:
      10 +
      2 * reductionLevels +
      perRound +
      Number(maximumIterations > 0) +
      maximumIterations * (perRound + backward + 5)
  };
}
