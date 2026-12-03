// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUSphereRadius,
  GPU_PLANAR_OR_GREAT_CIRCLE_SPATIAL_CONTEXT_SUPPORT,
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateFiniteNumber,
  validateMaximumCount,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  GPU_MULTIMODAL_ANALOGUE_SEARCH_MAXIMUM_BLOCK_COUNT,
  GPU_MULTIMODAL_ANALOGUE_SEARCH_MAXIMUM_COLUMN_COUNT,
  MINIMUM_NORMAL_FLOAT32
} from './analogue-search-parameters';
import type {GPUMultimodalAnalogueSearchBlock} from './gpu-multimodal-analogue-search';

const SPATIAL_CONTEXT_SUPPORT = {
  ...GPU_PLANAR_OR_GREAT_CIRCLE_SPATIAL_CONTEXT_SUPPORT,
  metricsByCoordinateSpace: {planar: ['native'], 'longitude-latitude': ['great-circle']},
  measure: 'distance'
} as const;

/** Leaves room for multiplying a rounded central angle by the rounded sphere radius. */
const MAXIMUM_SPHERE_RADIUS = 2 ** 126;

/** Captures the contiguous block descriptors shared by the direct and operation forms. */
export function captureAnalogueSearchBlocks(
  id: string,
  inputBlocks: readonly GPUMultimodalAnalogueSearchBlock[],
  maximumColumnCount = GPU_MULTIMODAL_ANALOGUE_SEARCH_MAXIMUM_COLUMN_COUNT,
  maximumBlockCount = GPU_MULTIMODAL_ANALOGUE_SEARCH_MAXIMUM_BLOCK_COUNT
) {
  validateRequirement(id, Array.isArray(inputBlocks), 'blocks must be an array');
  const blockCount = inputBlocks.length;
  validateCapacity(id, 'blocks length', blockCount, 1, maximumBlockCount);
  let columnCount = 0;
  const blocks = Array.from({length: blockCount}, (_, blockIndex) => {
    const inputBlock = inputBlocks[blockIndex];
    const name = `blocks[${blockIndex}]`;
    validateRequirement(
      id,
      inputBlock !== null && typeof inputBlock === 'object',
      `${name} must be a block descriptor`
    );
    const block = captureConstructionFields(inputBlock, ['columnCount', 'metric']);
    validateCapacity(id, `${name}.columnCount`, block.columnCount, 1, maximumColumnCount);
    validateRequirement(
      id,
      block.metric === 'cosine' || block.metric === 'euclidean',
      `${name}.metric must be 'cosine' or 'euclidean'`
    );
    columnCount += block.columnCount;
    return block;
  });
  validateMaximumCount(id, 'total blocks columnCount', columnCount, maximumColumnCount);
  return {blocks: Object.freeze(blocks), columnCount};
}

/** Resolves the shared planar or great-circle exclusion context. */
export function resolveAnalogueSearchSpatialContext(id: string, context?: GPUSpatialContext) {
  const spatialContext = resolveGPUSpatialContext(
    `${id} spatialContext`,
    context,
    SPATIAL_CONTEXT_SUPPORT
  );
  const sphereRadius =
    spatialContext.coordinateSpace === 'longitude-latitude'
      ? getGPUSphereRadius(spatialContext)
      : undefined;
  if (sphereRadius !== undefined) {
    validateFiniteNumber(
      id,
      'spatialContext.sphereRadius',
      sphereRadius,
      MINIMUM_NORMAL_FLOAT32,
      MAXIMUM_SPHERE_RADIUS
    );
  }
  return {spatialContext, sphereRadius};
}
