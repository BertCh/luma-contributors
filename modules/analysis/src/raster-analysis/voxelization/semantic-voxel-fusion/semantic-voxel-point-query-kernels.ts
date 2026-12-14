// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  getVolumeDimensions,
  VOLUME_DIMENSIONS_WGSL,
  VOLUME_GRID_WGSL
} from '../voxelization-kernels';
import {VOXEL_GRID_COMPARISON_WGSL} from '../voxelization-predicates-wgsl';
import type {SemanticVoxelFusionPlan} from './semantic-voxel-fusion-kernels';

export function getSemanticVoxelPointQueryNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  plan: SemanticVoxelFusionPlan,
  scratch: GraphDataView<'uint32'>,
  readyWord: number
): GPUCommandNode<Parameters>[] {
  const {id, grid, occupancy, pointQuery, output, featureCount} = plan;
  if (!pointQuery || pointQuery.positions.length === 0) {
    return [];
  }
  const pointCount = pointQuery.positions.length;
  const operation = 'GPUSemanticVoxelFusion';

  return [
    createWGSLKernelNode(graph, {
      id: `${id}-sample-points`,
      operation,
      invocationCount: pointCount,
      bindings: [
        getWGSLKernelBinding('parameters', grid.parameters),
        getWGSLKernelBinding('scratch', scratch),
        getWGSLKernelBinding('positions', pointQuery.positions),
        ...(occupancy ? [getWGSLKernelBinding('occupancy', occupancy)] : []),
        {...getWGSLKernelBinding('mean', output.mean), type: 'u32'},
        getWGSLKernelBinding('voxelValidity', output.validity),
        {
          ...getWGSLKernelBinding('attributes', pointQuery.output.attributes, 'read_write'),
          type: 'u32'
        },
        getWGSLKernelBinding('pointValidity', pointQuery.output.validity, 'read_write')
      ],
      constants: {...getVolumeDimensions(grid), FEATURE_COUNT: featureCount},
      declarations: /* wgsl */ `
${VOLUME_GRID_WGSL}
${VOLUME_DIMENSIONS_WGSL}
${VOXEL_GRID_COMPARISON_WGSL}
override FEATURE_COUNT: u32;
const INVALID_VOXEL = 0xffffffffu;
fn getSupportedPointVoxel(pointRow: u32) -> u32 {
  if (scratch[scratchOffset + ${readyWord}u] == 0u) { return INVALID_VOXEL; }
  let positionWord = positionsOffset + pointRow * 3u;
  let position = vec3f(positions[positionWord], positions[positionWord + 1u],
    positions[positionWord + 2u]);
  if (!isFinitePosition(position)) { return INVALID_VOXEL; }
  let origin = getOrigin();
  let size = getVoxelSize();
  let coordinates = vec3i(
    getPointVoxelAxis(position.x, origin.x, size, WIDTH),
    getPointVoxelAxis(position.y, origin.y, size, HEIGHT),
    getPointVoxelAxis(position.z, origin.z, size, DEPTH)
  );
  if (any(coordinates < vec3i(0))) { return INVALID_VOXEL; }
  let voxel = getVolumeIndex(vec3u(coordinates));
  ${
    occupancy
      ? 'if ((occupancy[occupancyOffset + voxel / 32u] & (1u << (voxel % 32u))) == 0u) { return INVALID_VOXEL; }'
      : ''
  }
  if (voxelValidity[voxelValidityOffset + voxel] == 0u) { return INVALID_VOXEL; }
  return voxel;
}`,
      body: /* wgsl */ `
let voxel = getSupportedPointVoxel(index);
let supported = voxel != INVALID_VOXEL;
let attributeBase = attributesOffset + index * FEATURE_COUNT;
for (var feature = 0u; feature < FEATURE_COUNT; feature++) {
  var valueWord = 0x7fc00000u;
  if (supported) { valueWord = mean[meanOffset + voxel * FEATURE_COUNT + feature]; }
  attributes[attributeBase + feature] = valueWord;
}
pointValidity[pointValidityOffset + index] = u32(supported);`
    }),
    // Publish lineage independently so the sampling kernel fits the portable eight storage slots.
    createWGSLKernelNode(graph, {
      id: `${id}-publish-point-source-ids`,
      operation,
      invocationCount: pointCount,
      bindings: [
        getWGSLKernelBinding('sourceIds', pointQuery.sourceIds),
        getWGSLKernelBinding('pointSourceIds', pointQuery.output.sourceIds, 'read_write')
      ],
      body: 'pointSourceIds[pointSourceIdsOffset + index] = sourceIds[sourceIdsOffset + index];'
    })
  ];
}
