// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {captureConstructionFields} from '../../../analysis-core/kernels/construction-snapshot';
import {
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import type {GPUSemanticVoxelFusionPointQuery} from './gpu-semantic-voxel-fusion';
import {GPU_SEMANTIC_VOXEL_FUSION_MAXIMUM_BINDING_BYTES} from './semantic-voxel-fusion-parameters';

/** Snapshots the optional port maps, retaining the live views. */
export function captureSemanticVoxelPointQuery(
  id: string,
  source: GPUSemanticVoxelFusionPointQuery,
  featureCount: number
): GPUSemanticVoxelFusionPointQuery {
  validateRequirement(
    id,
    source != null && typeof source === 'object',
    'pointQuery must be an object'
  );
  const query = captureConstructionFields(source, ['positions', 'sourceIds', 'output']);
  validateRequirement(
    id,
    query.output != null && typeof query.output === 'object',
    'pointQuery.output must be an object'
  );
  const output = captureConstructionFields(query.output, ['attributes', 'sourceIds', 'validity']);
  const identity = {id, contributor: 'GPUSemanticVoxelFusion'};
  validateSinglePackedView(query.positions, ['float32x3'], identity, 'pointQuery.positions');
  const pointCount = query.positions.length;
  const attributeCount = pointCount * featureCount;
  for (const [name, byteLength] of [
    ['pointQuery.positions byte length', pointCount * 12],
    ['pointQuery.output.attributes byte length', attributeCount * 4]
  ] as const) {
    validateMaximumCount(
      id,
      name,
      byteLength,
      GPU_SEMANTIC_VOXEL_FUSION_MAXIMUM_BINDING_BYTES,
      'GPU_SEMANTIC_VOXEL_FUSION_MAXIMUM_BINDING_BYTES'
    );
  }
  const alignedViews = [
    ['pointQuery.sourceIds', query.sourceIds, 'uint32', pointCount],
    ['pointQuery.output.attributes', output.attributes, 'float32', attributeCount],
    ['pointQuery.output.sourceIds', output.sourceIds, 'uint32', pointCount],
    ['pointQuery.output.validity', output.validity, 'uint32', pointCount]
  ] as const;
  for (const [name, view, format, length] of alignedViews) {
    validateSinglePackedView(view, [format], identity, name);
    validateViewLength(id, name, view, length);
  }
  return {...query, output};
}
