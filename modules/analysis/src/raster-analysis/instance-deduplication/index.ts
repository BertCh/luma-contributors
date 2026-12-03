// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export {GPUInstanceDeduplication} from './gpu-instance-deduplication';
export type {
  GPUInstanceDeduplicationBoxOutput,
  GPUInstanceDeduplicationBoxProps,
  GPUInstanceDeduplicationMaskOutput,
  GPUInstanceDeduplicationMaskProps,
  GPUInstanceDeduplicationMaskTile,
  GPUInstanceDeduplicationOutput,
  GPUInstanceDeduplicationProps
} from './gpu-instance-deduplication';
export {getGPUInstanceDeduplicationParameterValues} from './instance-deduplication-parameters';
export type {GPUInstanceDeduplicationParameters} from './instance-deduplication-parameters';
export {
  MAXIMUM_DEDUPLICATION_BOX_COUNT,
  MAXIMUM_SOFT_DEDUPLICATION_BOX_COUNT,
  MAXIMUM_DEDUPLICATION_INSTANCE_COUNT,
  MAXIMUM_DEDUPLICATION_TILE_COUNT,
  MAXIMUM_DEDUPLICATION_PAIR_CAPACITY,
  MAXIMUM_DEDUPLICATION_TILE_CELL_COUNT,
  MAXIMUM_DEDUPLICATION_ITERATIONS,
  DEDUPLICATION_BACKGROUND
} from './instance-deduplication-layout';
export {GPUInstanceDeduplicationOperation} from './gpu-instance-deduplication-operation';
export type {GPUInstanceDeduplicationOperationProps} from './gpu-instance-deduplication-operation';
export {
  CPUInstanceDeduplicationOperation,
  computeBoxInstanceDeduplicationOnCPU
} from './cpu-instance-deduplication-operation';
export type {
  CPUInstanceDeduplicationBoxInput,
  CPUInstanceDeduplicationBoxOptions,
  CPUInstanceDeduplicationBoxResult
} from './cpu-instance-deduplication-operation';
