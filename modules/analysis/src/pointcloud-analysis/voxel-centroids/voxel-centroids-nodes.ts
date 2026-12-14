// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode
} from '@luma.gl/graph/api';
import {GPUSort} from '@luma.gl/graph/gpu-primitives';
import {validateMaximumCount} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {createSortedSegmentOffsetsNode} from '../../analysis-core/kernels/sorted-segment-offsets';
import {getSortKeyBits} from '../../analysis-core/kernels/sorted-segment-sums';
import {createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {validatePointCloudGridIndexBindings} from '../operations/pointcloud-grid-index';
import {
  getPointCloudKernelDeclarations,
  getPointCloudKernelNodes,
  validatePointCloudScratchBindings
} from '../operations/pointcloud-kernel-nodes';
import type {GPUPointCloudVoxelCentroidsProps} from './gpu-pointcloud-voxel-centroids';
import {
  getVoxelCentroidPublicationWGSL,
  getVoxelKeyWGSL,
  getVoxelGridValidityWGSL,
  VOXEL_MEAN_MERGE_WGSL
} from './voxel-centroids-kernels';

/** Each successive level stores only full, disjoint pairs. A leftover child is kept below. */
export function getVoxelCentroidTreeShape(pointCount: number): {
  treeLength: number;
  levelCount: number;
} {
  let treeLength = 0;
  let levelCount = 0;
  for (let levelLength = pointCount; levelLength > 0; levelLength = Math.floor(levelLength / 2)) {
    treeLength += levelLength;
    levelCount++;
  }
  return {treeLength, levelCount};
}

export function getVoxelCentroidNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: GPUPointCloudVoxelCentroidsProps,
  voxelCount: number
): GPUCommandNode<Parameters>[] {
  const {positions, mask, parameters, gridSize, output} = props;
  const {
    counts,
    centroids,
    representatives,
    status: {complete}
  } = output;
  const outputs = {counts, centroids, representatives};
  const pointCount = positions.length;
  const {treeLength, levelCount} = getVoxelCentroidTreeShape(pointCount);
  validateGraphChunkBindingRanges(graph, id, {positions, mask, parameters, ...outputs, complete});
  validateMaximumCount(
    id,
    'storage bindings per kernel',
    pointCount ? 6 : 3,
    graph.device.limits.maxStorageBuffersPerShaderStage
  );
  if (pointCount) {
    validatePointCloudGridIndexBindings(graph, id, positions, gridSize);
    validatePointCloudScratchBindings(graph, id, {'centroid mean tree': treeLength * 12});
  }
  const nodes = [
    createWGSLKernelNode<Parameters>(graph, {
      id: `${id}-grid-status`,
      operation: 'GPUPointCloudVoxelCentroids',
      invocationCount: 1,
      bindings: [
        {name: 'parameters', view: parameters, type: 'f32', access: 'read'},
        {name: 'complete', view: complete, type: 'u32', access: 'read_write'}
      ],
      declarations: `${getPointCloudKernelDeclarations({inputs: {parameters}, outputs: {complete}})}
${getVoxelGridValidityWGSL(gridSize)}`,
      body: 'writeComplete(0u, u32(validVoxelGrid()));'
    })
  ];
  const emptyVoxelBody = `writeCounts(index, 0u);
writeCentroids(index, vec3f(0.0));
writeRepresentatives(index, 0xffffffffu);`;
  if (!pointCount) {
    nodes.push(
      ...getPointCloudKernelNodes(graph, {
        id: `${id}-empty`,
        length: voxelCount,
        inputs: {},
        outputs,
        body: emptyVoxelBody
      })
    );
    return nodes;
  }

  const keys = createTransientView(graph, `${id}-internal-keys`, 'uint32', pointCount);
  const sourceRows = createTransientView(graph, `${id}-internal-source-rows`, 'uint32', pointCount);
  const sortedKeys = createTransientView(graph, `${id}-internal-sorted-keys`, 'uint32', pointCount);
  const sortedRows = createTransientView(graph, `${id}-internal-sorted-rows`, 'uint32', pointCount);
  const segmentOffsets = createTransientView(
    graph,
    `${id}-internal-segment-offsets`,
    'uint32',
    voxelCount + 1
  );
  const meanTree = createTransientView(graph, `${id}-internal-mean-tree`, 'float32x3', treeLength);

  nodes.push(
    ...getPointCloudKernelNodes(graph, {
      id: `${id}-bin`,
      length: pointCount,
      inputs: {positions, parameters, complete, ...(mask ? {mask} : {})},
      outputs: {keys, sourceRows},
      declarations: getVoxelKeyWGSL(gridSize),
      body: `writeSourceRows(index, index);
var key = ${voxelCount}u;
if (readComplete(0u) != 0u${mask ? ' && readMask(index) != 0u' : ''}) {
  key = getVoxelKey(readPositions(index));
}
writeKeys(index, key);`
    })
  );
  nodes.push(
    ...new GPUSort({
      id: `${id}-sort`,
      keys,
      values: sourceRows,
      outputKeys: sortedKeys,
      outputValues: sortedRows,
      keyBits: getSortKeyBits(voxelCount)
    }).getCommandNodes(graph)
  );
  nodes.push(
    createSortedSegmentOffsetsNode<Parameters>(graph, {
      id: `${id}-segment-offsets`,
      operation: 'GPUPointCloudVoxelCentroids',
      segmentCount: voxelCount,
      sortedKeys,
      segmentOffsets
    })
  );
  nodes.push(
    ...getPointCloudKernelNodes(graph, {
      id: `${id}-leaves`,
      length: pointCount,
      inputs: {positions, sortedRows, sortedKeys},
      outputs: {meanTree},
      body: `var point = vec3f(0.0);
if (readSortedKeys(index) < ${voxelCount}u) { point = readPositions(readSortedRows(index)); }
writeMeanTree(index, point);`
    })
  );

  let childOffset = 0;
  let childCount = pointCount;
  for (let level = 1; level < levelCount; level++) {
    const parentOffset = childOffset + childCount;
    const parentCount = Math.floor(childCount / 2);
    const span = 2 ** (level - 1);
    // Reads and writes hit disjoint ranges of one binding. Separate nodes order tree levels.
    nodes.push(
      ...getPointCloudKernelNodes(graph, {
        id: `${id}-tree-level-${level}`,
        length: parentCount,
        inputs: {},
        outputs: {meanTree},
        declarations: VOXEL_MEAN_MERGE_WGSL,
        body: `let child = ${childOffset}u + 2u * index;
let mean = mergeVoxelMeans(readMeanTree(child), readMeanTree(child + 1u), ${span}u, ${span}u);
writeMeanTree(${parentOffset}u + index, mean);`
      })
    );
    childOffset = parentOffset;
    childCount = parentCount;
  }
  nodes.push(
    ...getPointCloudKernelNodes(graph, {
      id: `${id}-publish`,
      length: voxelCount,
      inputs: {segmentOffsets, sortedRows, meanTree},
      outputs,
      declarations: VOXEL_MEAN_MERGE_WGSL,
      body: getVoxelCentroidPublicationWGSL(pointCount, levelCount)
    })
  );
  return nodes;
}
