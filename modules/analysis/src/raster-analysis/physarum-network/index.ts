// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export {GPUPhysarumNetwork} from './gpu-physarum-network';
export type {
  GPUPhysarumNetworkOutput,
  GPUPhysarumNetworkProps,
  GPUPhysarumNetworkState,
  GPUPhysarumNetworkStatus
} from './gpu-physarum-network';
export {
  getGPUPhysarumNetworkParameterValues,
  getGPUPhysarumNetworkUint32ParameterValues,
  GPU_PHYSARUM_NETWORK_DEPOSIT_SCALE,
  GPU_PHYSARUM_NETWORK_MAXIMUM_AGENT_COUNT,
  GPU_PHYSARUM_NETWORK_MAXIMUM_CELL_COUNT,
  GPU_PHYSARUM_NETWORK_MAXIMUM_DEPOSIT_AMOUNT,
  GPU_PHYSARUM_NETWORK_MAXIMUM_DIMENSION,
  GPU_PHYSARUM_NETWORK_MAXIMUM_STEP_COUNT,
  GPU_PHYSARUM_NETWORK_PARAMETER_LENGTH,
  GPU_PHYSARUM_NETWORK_UINT32_PARAMETER_LENGTH
} from './physarum-network-parameters';
export type {
  GPUPhysarumNetworkSettings,
  GPUPhysarumNetworkUint32Settings
} from './physarum-network-parameters';
