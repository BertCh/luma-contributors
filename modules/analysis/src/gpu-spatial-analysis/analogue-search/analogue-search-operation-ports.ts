// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateMaximumCount,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  GPU_MULTIMODAL_ANALOGUE_SEARCH_MAXIMUM_BLOCK_COUNT,
  GPU_MULTIMODAL_ANALOGUE_SEARCH_MAXIMUM_COLUMN_COUNT,
  GPU_MULTIMODAL_ANALOGUE_SEARCH_MAXIMUM_PAIR_COLUMN_COUNT,
  GPU_MULTIMODAL_ANALOGUE_SEARCH_MAXIMUM_PAIR_COUNT,
  GPU_MULTIMODAL_ANALOGUE_SEARCH_MAXIMUM_QUERY_COUNT,
  GPU_MULTIMODAL_ANALOGUE_SEARCH_MAXIMUM_RESULT_CAPACITY,
  GPU_MULTIMODAL_ANALOGUE_SEARCH_MAXIMUM_ROW_COUNT
} from './analogue-search-parameters';
import {
  captureAnalogueSearchBlocks,
  resolveAnalogueSearchSpatialContext
} from './analogue-search-shape';
import type {GPUMultimodalAnalogueSearchProps} from './gpu-multimodal-analogue-search';

/** Keeps packed matrix and result indices within the uint32 row address space. */
const MAXIMUM_PACKED_LENGTH = 0xffffffff;

/** Graph value names and fixed dimensions shared by the GPU and CPU search operations. */
export type MultimodalAnalogueSearchOperationProps = Pick<
  GPUMultimodalAnalogueSearchProps,
  'id' | 'blocks' | 'spatialContext' | 'resultCapacity' | 'maximumPairCount'
> & {
  /** Number of places in the feature table. */
  rowCount: number;
  /** Number of entries in queryIds. */
  queryCount: number;
  /** Packed row-major float32 features. */
  values: string;
  /** Packed uint32 source row indices, one per query. */
  queryIds: string;
  /** Optional packed uint32 block presence flags in (place, block) order. */
  blockMask?: string;
  /** Optional packed uint32 candidate flags, one per place. */
  mask?: string;
  /** Optional packed uint32 candidate flags in (query, place) order. */
  regionMask?: string;
  /** Optional packed float32x2 place positions. */
  positions?: string;
  /** Packed float32 exclusion radius followed by one weight per block. CPU-only shapes with
   * more than eight blocks supply these words directly. */
  parameters: string;
  output: {
    topIds: string;
    distances: string;
    validity: string;
    counts: string;
    contributions: string;
    status: {complete: string};
  };
};

type AnalogueSearchShapeOptions = Pick<
  MultimodalAnalogueSearchOperationProps,
  | 'id'
  | 'blocks'
  | 'spatialContext'
  | 'rowCount'
  | 'queryCount'
  | 'resultCapacity'
  | 'maximumPairCount'
>;

/** Snapshots and preflights the fixed dimensions. The CPU drops GPU-only work and scratch caps. */
export function resolveAnalogueSearchOperationShape(
  options: AnalogueSearchShapeOptions,
  execution: 'gpu' | 'cpu'
) {
  const {
    id: inputId,
    rowCount,
    queryCount,
    resultCapacity,
    maximumPairCount,
    blocks: inputBlocks,
    spatialContext: inputSpatialContext
  } = captureConstructionFields(options, [
    'id',
    'rowCount',
    'queryCount',
    'resultCapacity',
    'maximumPairCount',
    'blocks',
    'spatialContext'
  ]);
  const id = inputId ?? 'multimodal-analogue-search';
  const useGPU = execution === 'gpu';
  const {blocks, columnCount} = captureAnalogueSearchBlocks(
    id,
    inputBlocks,
    useGPU ? GPU_MULTIMODAL_ANALOGUE_SEARCH_MAXIMUM_COLUMN_COUNT : MAXIMUM_PACKED_LENGTH,
    // The control row for the exclusion radius precedes the per-block weights.
    useGPU ? GPU_MULTIMODAL_ANALOGUE_SEARCH_MAXIMUM_BLOCK_COUNT : MAXIMUM_PACKED_LENGTH - 1
  );
  validateCapacity(
    id,
    'rowCount',
    rowCount,
    1,
    useGPU ? GPU_MULTIMODAL_ANALOGUE_SEARCH_MAXIMUM_ROW_COUNT : MAXIMUM_PACKED_LENGTH
  );
  validateCapacity(
    id,
    'queryCount',
    queryCount,
    1,
    useGPU ? GPU_MULTIMODAL_ANALOGUE_SEARCH_MAXIMUM_QUERY_COUNT : MAXIMUM_PACKED_LENGTH
  );
  validateCapacity(
    id,
    'maximumPairCount',
    maximumPairCount,
    1,
    useGPU ? GPU_MULTIMODAL_ANALOGUE_SEARCH_MAXIMUM_PAIR_COUNT : Number.MAX_SAFE_INTEGER
  );
  const pairCount = rowCount * queryCount;
  validateMaximumCount(
    id,
    'rowCount times queryCount (maximumPairCount)',
    pairCount,
    maximumPairCount
  );
  if (useGPU) {
    validateMaximumCount(
      id,
      'rowCount times queryCount times total columnCount',
      pairCount * columnCount,
      GPU_MULTIMODAL_ANALOGUE_SEARCH_MAXIMUM_PAIR_COLUMN_COUNT
    );
  }
  validateCapacity(
    id,
    'resultCapacity',
    resultCapacity,
    1,
    useGPU ? Math.min(rowCount, GPU_MULTIMODAL_ANALOGUE_SEARCH_MAXIMUM_RESULT_CAPACITY) : rowCount
  );
  const valueLength = rowCount * columnCount;
  const resultLength = queryCount * resultCapacity;
  const contributionLength = resultLength * blocks.length;
  validateMaximumCount(id, 'rowCount times total columnCount', valueLength, MAXIMUM_PACKED_LENGTH);
  validateMaximumCount(
    id,
    'queryCount times resultCapacity times blocks length',
    contributionLength,
    MAXIMUM_PACKED_LENGTH
  );
  return {
    id,
    rowCount,
    queryCount,
    resultCapacity,
    maximumPairCount,
    blocks,
    columnCount,
    pairCount,
    valueLength,
    parameterLength: 1 + blocks.length,
    resultLength,
    contributionLength,
    ...resolveAnalogueSearchSpatialContext(id, inputSpatialContext)
  };
}

/** Shared port declarations and snapshots for the two graph operations. */
export function resolveAnalogueSearchOperationPorts(
  props: MultimodalAnalogueSearchOperationProps,
  execution: 'gpu' | 'cpu'
) {
  const shape = resolveAnalogueSearchOperationShape(props, execution);
  const {id, queryCount, resultLength, contributionLength} = shape;
  const {values, queryIds, blockMask, mask, regionMask, positions, parameters, output} =
    captureConstructionFields(props, [
      'values',
      'queryIds',
      'blockMask',
      'mask',
      'regionMask',
      'positions',
      'parameters',
      'output'
    ]);
  validateRequirement(
    id,
    output !== null && typeof output === 'object',
    'output must be a port map'
  );
  const outputNames = captureConstructionFields(output, [
    'topIds',
    'distances',
    'validity',
    'counts',
    'contributions',
    'status'
  ]);
  validateRequirement(
    id,
    outputNames.status !== null && typeof outputNames.status === 'object',
    'output.status must declare complete'
  );
  const {complete} = captureWritableStatusFields(
    id,
    outputNames.status,
    ['complete'],
    'output.status',
    'resource-names'
  );
  const inputs = {
    values,
    queryIds,
    ...(blockMask === undefined ? {} : {blockMask}),
    ...(mask === undefined ? {} : {mask}),
    ...(regionMask === undefined ? {} : {regionMask}),
    ...(positions === undefined ? {} : {positions}),
    parameters
  };
  const outputs = {
    topIds: {value: outputNames.topIds, format: 'uint32', length: resultLength},
    distances: {value: outputNames.distances, format: 'float32', length: resultLength},
    validity: {value: outputNames.validity, format: 'uint32', length: resultLength},
    counts: {value: outputNames.counts, format: 'uint32', length: queryCount},
    contributions: {
      value: outputNames.contributions,
      format: 'float32',
      length: contributionLength
    },
    complete: {value: complete, format: 'uint32', length: 1}
  } as const;
  return {shape, inputs, outputs};
}
