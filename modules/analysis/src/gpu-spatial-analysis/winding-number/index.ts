// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export {GPUWindingNumber} from './gpu-winding-number';
export type {
  GPUWindingNumberMeshInput,
  GPUWindingNumberOutput,
  GPUWindingNumberProps,
  GPUWindingNumberRingInput
} from './gpu-winding-number';
export {
  getGPUWindingNumberParameterValues,
  GPU_WINDING_NUMBER_DEFAULT_THRESHOLD,
  GPU_WINDING_NUMBER_DEFAULT_TILE_BUDGET,
  GPU_WINDING_NUMBER_MAXIMUM_MESH_POSITION_COUNT,
  GPU_WINDING_NUMBER_MAXIMUM_PRIMITIVE_COUNT,
  GPU_WINDING_NUMBER_MAXIMUM_QUERY_COUNT,
  GPU_WINDING_NUMBER_MAXIMUM_TILE_BUDGET,
  GPU_WINDING_NUMBER_TILE_SIZE
} from './winding-number-parameters';
