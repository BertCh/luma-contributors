// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export {GPUMeshSimplification} from './gpu-mesh-simplification';
export type {
  GPUMeshSimplificationOutput,
  GPUMeshSimplificationProps,
  GPUMeshSimplificationStatus
} from './gpu-mesh-simplification';
export {GPUMeshSimplificationOperation} from './gpu-mesh-simplification-operation';
export type {MeshSimplificationOperationProps} from './gpu-mesh-simplification-operation';
export {
  getGPUMeshSimplificationParameterValues,
  GPU_MESH_SIMPLIFICATION_MAXIMUM_COORDINATE,
  GPU_MESH_SIMPLIFICATION_MAXIMUM_ERROR,
  GPU_MESH_SIMPLIFICATION_MAXIMUM_INCIDENT_FACES,
  GPU_MESH_SIMPLIFICATION_MAXIMUM_TRIANGLE_COUNT,
  GPU_MESH_SIMPLIFICATION_MAXIMUM_VERTEX_COUNT,
  GPU_MESH_SIMPLIFICATION_PARAMETER_LENGTH
} from './mesh-simplification-parameters';
