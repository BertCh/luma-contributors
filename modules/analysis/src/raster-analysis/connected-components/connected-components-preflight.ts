// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {getSegmentSumDispatchShape} from '../../analysis-core/kernels/sorted-segment-sums';
import {preflightWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {validateRasterStorageBindings} from '../raster-grid/raster-storage-preflight';
import {
  COMPONENT_DENSE_WORKGROUP_DIMENSION,
  COMPONENT_WORKGROUP_SIZE
} from './connected-components-parameters';

/** Checks raster component limits before graph declaration and returns the solver workgroup count. @internal */
export function preflightRasterConnectedComponents<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  grid: GPURasterMetadata,
  connectivity: 4 | 8,
  views: readonly (GraphDataView | undefined)[],
  valueCapacity = 0
): number {
  const {width, height} = grid;
  const cellCount = width * height;
  const wordBytes = Uint32Array.BYTES_PER_ELEMENT;
  validateGraphViewsBelongToGraph(id, graph, views);
  validateRasterStorageBindings(
    graph,
    id,
    views.filter(view => view && view.length > 0),
    {
      'raster cell plane': cellCount * wordBytes,
      'component adjacency offsets': (cellCount + 1) * wordBytes,
      'component adjacency neighbors': cellCount * (connectivity === 8 ? 4 : 2) * wordBytes,
      'iteration dispatch gate': 24,
      'value segment offsets': valueCapacity > 0 ? (valueCapacity + 1) * wordBytes : 0
    }
  );

  const {limits} = graph.device;
  validateRequirement(id, graph.device.type === 'webgpu', 'device must support WebGPU');
  validateRequirement(
    id,
    limits.maxComputeWorkgroupSizeX >= COMPONENT_WORKGROUP_SIZE &&
      limits.maxComputeInvocationsPerWorkgroup >= COMPONENT_WORKGROUP_SIZE &&
      limits.maxComputeWorkgroupSizeY >= COMPONENT_DENSE_WORKGROUP_DIMENSION,
    'device must support a 256-thread linear and an 8 × 8 raster workgroup'
  );
  validateMaximumCount(
    id,
    'storage bindings per shader stage',
    7,
    limits.maxStorageBuffersPerShaderStage
  );
  const maximumAxis = COMPONENT_DENSE_WORKGROUP_DIMENSION * limits.maxComputeWorkgroupsPerDimension;
  validateMaximumCount(id, 'grid width', width, maximumAxis);
  validateMaximumCount(id, 'grid height', height, maximumAxis);
  const {layout: solverLayout} = preflightWGSLKernelNode(graph, {
    id,
    operation: `${id} grid cell count`,
    bindings: [],
    invocationCount: cellCount,
    workgroupSize: COMPONENT_WORKGROUP_SIZE
  });
  if (valueCapacity > 0) {
    const [invocationCount, workgroupSize] = getSegmentSumDispatchShape(valueCapacity);
    preflightWGSLKernelNode(graph, {
      id,
      operation: `${id} output.components capacity`,
      bindings: [],
      invocationCount,
      workgroupSize
    });
  }

  return solverLayout.x * solverLayout.y * solverLayout.z;
}
