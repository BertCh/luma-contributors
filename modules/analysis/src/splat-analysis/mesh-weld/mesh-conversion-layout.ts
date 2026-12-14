// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPUSpatialContext} from '../../analysis-core/contracts/spatial-context';
import {resolveGPUSpatialContext} from '../../analysis-core/contracts/spatial-context';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateGPUStorageBindingByteLength,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  getAutomaticWGSLKernelWorkgroupSize,
  preflightWGSLKernelNode
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {validateIndexedMeshCartesianFrame} from '../../analysis-core/representation-contract/indexed-mesh-cartesian-frame';
import type {GPURepresentationFrame} from '../../analysis-core/representation-contract/representation-descriptor';
import {
  GPU_MESH_CONVERSION_MAXIMUM_TRIANGLES,
  GPU_MESH_CONVERSION_MAXIMUM_VERTICES
} from './mesh-weld-parameters';

export const COMPACT_STATUS_FIELDS = ['count', 'requiredCount', 'overflow', 'complete'] as const;

export function resolveMeshConversionContext(
  id: string,
  frame: GPURepresentationFrame
): GPUSpatialContext {
  const spatialContext = resolveGPUSpatialContext(id, frame.spatialContext, {
    coordinateSpaces: ['planar'],
    metrics: ['native']
  });
  validateIndexedMeshCartesianFrame(id, frame, spatialContext);
  return spatialContext;
}

export function validateMeshSoupCapacity(
  id: string,
  path: string,
  positions: GraphDataView<'float32x3'>
): number {
  validateSinglePackedView(positions, ['float32x3'], `${id} ${path}`, id);
  const triangleCapacity = positions.length / 3;
  validateCapacity(
    id,
    `${path}.length / 3 (triangle capacity)`,
    triangleCapacity,
    0,
    GPU_MESH_CONVERSION_MAXIMUM_TRIANGLES,
    'GPU_MESH_CONVERSION_MAXIMUM_TRIANGLES'
  );
  return triangleCapacity;
}

export function validateIndexedMeshCapacity(
  id: string,
  path: string,
  positions: GraphDataView<'float32x3'>,
  triangles: GraphDataView<'uint32x3'>
): void {
  validateCapacity(
    id,
    `${path}.positions.length`,
    positions.length,
    0,
    GPU_MESH_CONVERSION_MAXIMUM_VERTICES,
    'GPU_MESH_CONVERSION_MAXIMUM_VERTICES'
  );
  validateCapacity(
    id,
    `${path}.triangles.length`,
    triangles.length,
    0,
    GPU_MESH_CONVERSION_MAXIMUM_TRIANGLES,
    'GPU_MESH_CONVERSION_MAXIMUM_TRIANGLES'
  );
}

export function validateMeshStatusWord(
  id: string,
  path: string,
  view: GraphDataView<'uint32'> | undefined
): void {
  validateRequirement(id, view != null, `${path} must give one packed uint32 row`);
  validateSinglePackedView(view, ['uint32'], `${id} ${path}`, id);
  validateViewLength(id, path, view, 1);
}

export function validateMeshConversionScratch<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  wordCount: number
): void {
  const byteLength = wordCount * Uint32Array.BYTES_PER_ELEMENT;
  validateCapacity(
    id,
    'mesh scratch allocation byteLength',
    byteLength,
    0,
    graph.device.limits.maxBufferSize,
    'device maxBufferSize'
  );
  validateGPUStorageBindingByteLength(
    graph.device,
    id,
    'mesh scratch',
    byteLength,
    'reduce the input capacities'
  );
}

export function validateMeshConversionBindings<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  declaredViews: readonly (GraphDataView | undefined)[],
  bindings: Readonly<Record<string, GraphDataView | undefined>>
): void {
  validateGraphViewsBelongToGraph(id, graph, declaredViews);
  validateGraphChunkBindingRanges(graph, id, bindings);
}

export function preflightMeshConversionKernels<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  maximumBindings: number,
  rowCount: number
): void {
  validateMaximumCount(
    id,
    'storage bindings per kernel',
    maximumBindings,
    graph.device.limits.maxStorageBuffersPerShaderStage,
    'device maxStorageBuffersPerShaderStage'
  );
  // Data routes use published 256-thread primitives. Their largest dispatch is one
  // invocation per row, including the radix histograms, which have fewer rows than the keys.
  // Local kernels use automatic sizing and cover smaller domains in no more workgroups.
  const workgroupSize = rowCount > 0 ? 256 : getAutomaticWGSLKernelWorkgroupSize(1);
  preflightWGSLKernelNode(graph, {
    id,
    operation: id,
    bindings: [],
    invocationCount: Math.max(1, rowCount),
    workgroupSize
  });
}
