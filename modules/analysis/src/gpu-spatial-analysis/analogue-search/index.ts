// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export {GPUMultimodalAnalogueSearch} from './gpu-multimodal-analogue-search';
export type {
  GPUMultimodalAnalogueSearchBlock,
  GPUMultimodalAnalogueSearchOutput,
  GPUMultimodalAnalogueSearchProps
} from './gpu-multimodal-analogue-search';
export {
  getGPUMultimodalAnalogueSearchParameterLength,
  getGPUMultimodalAnalogueSearchParameterValues,
  GPU_MULTIMODAL_ANALOGUE_SEARCH_MAXIMUM_BLOCK_COUNT,
  GPU_MULTIMODAL_ANALOGUE_SEARCH_MAXIMUM_COLUMN_COUNT,
  GPU_MULTIMODAL_ANALOGUE_SEARCH_MAXIMUM_PAIR_COLUMN_COUNT,
  GPU_MULTIMODAL_ANALOGUE_SEARCH_MAXIMUM_PAIR_COUNT,
  GPU_MULTIMODAL_ANALOGUE_SEARCH_MAXIMUM_QUERY_COUNT,
  GPU_MULTIMODAL_ANALOGUE_SEARCH_MAXIMUM_RESULT_CAPACITY,
  GPU_MULTIMODAL_ANALOGUE_SEARCH_MAXIMUM_ROW_COUNT
} from './analogue-search-parameters';
export type {GPUMultimodalAnalogueSearchSettings} from './analogue-search-parameters';
export {GPUMultimodalAnalogueSearchOperation} from './gpu-multimodal-analogue-search-operation';
export {
  CPUMultimodalAnalogueSearchOperation,
  computeMultimodalAnalogueSearchOnCPU
} from './cpu-multimodal-analogue-search-operation';
export type {
  CPUMultimodalAnalogueSearchInput,
  CPUMultimodalAnalogueSearchOptions,
  CPUMultimodalAnalogueSearchResult
} from './cpu-multimodal-analogue-search-operation';
export type {MultimodalAnalogueSearchOperationProps} from './analogue-search-operation-ports';
