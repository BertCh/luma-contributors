// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {
  GPUApproximationStatusPort,
  GPUCompletenessStatusPort,
  GPUInvalidStatusPort
} from '../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  validateWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {createProgressiveAggregationNodes} from './progressive-aggregation-kernels';
import {
  MAXIMUM_PROGRESSIVE_BIN_COUNT,
  MAXIMUM_PROGRESSIVE_GROUP_COUNT,
  MAXIMUM_PROGRESSIVE_HISTOGRAM_COUNT,
  MAXIMUM_PROGRESSIVE_POPULATION_ROW_COUNT
} from './progressive-aggregation-parameters';
import {PROGRESSIVE_SUM_WORD_COUNT} from './progressive-aggregation-sum';

type UintView = GraphDataView<'uint32'>;
type FloatView = GraphDataView<'float32'>;

export type GPUProgressiveAggregationStatus = Required<
  GPUCompletenessStatusPort & GPUApproximationStatusPort & GPUInvalidStatusPort
>;

/** Caller-owned buffers. Initialize all words to zero when starting a population. */
export type GPUProgressiveAggregationState = {
  /** Two words: next row offset in the permutation and sticky count of rejected rows. */
  progress: UintView;
  /** Running observed count, one per group. */
  count: UintView;
  /** Running exact signed 256-bit sum in units of 2^-149, eight little-endian uint32 words per group. */
  fixedPointSum: UintView;
  /** Running observed bin counts indexed by group * binCount + bin. */
  histogram: UintView;
};

/** Per-batch estimates for the full population. Error bounds are absolute radii. */
export type GPUProgressiveAggregationOutput = {
  /** One uint32: accepted rows counted so far. */
  rowCount: UintView;
  /** One float32: rowCount / populationRowCount, or 1 for an empty population. */
  coverage: FloatView;
  /** One estimate per group, including empty groups. */
  count: FloatView;
  /** The exact observed sum scaled by population size / prefix size and rounded once to float32. */
  sum: FloatView;
  /** Sample mean per group. NaN until that group has an observation. */
  mean: FloatView;
  /** One iff the group has an available mean. */
  validity: UintView;
  countErrorBound: FloatView;
  sumErrorBound: FloatView;
  /** Absolute radius around an available mean. Use the declared value range for an unseen group. */
  meanErrorBound: FloatView;
  /** Estimated bin counts indexed by group * binCount + bin. */
  histogram: FloatView;
  histogramErrorBound: FloatView;
  /**
   * complete certifies all population rows were counted. approximation marks a usable partial
   * result. invalidCount counts rejected rows and invalidates all estimates and radii.
   */
  status: GPUProgressiveAggregationStatus;
};

export type GPUProgressiveAggregationProps = {
  id?: string;
  populationRowCount: number;
  /** Declares that input batches follow a uniform permutation without replacement. */
  rowOrder: 'uniform-random';
  /** One mutable uint32 word: start of this batch within the uniformly random permutation. */
  rowOffset: UintView;
  groupCount: number;
  binCount: number;
  /** Dense group keys in [0, groupCount); each row belongs to one group. */
  keys: UintView;
  /** One finite float32 value per key, within the declared valueRange. */
  values: FloatView;
  /** Immutable contents from getGPUProgressiveAggregationParameterValues, with matching binCount. */
  parameters: UintView;
  state: GPUProgressiveAggregationState;
  output: GPUProgressiveAggregationOutput;
};

const STATUS_FIELDS = ['complete', 'approximation', 'invalidCount'] as const;
const STATE_FIELDS = ['progress', 'count', 'fixedPointSum', 'histogram'] as const;
const OUTPUT_FIELDS = [
  'rowCount',
  'coverage',
  'count',
  'sum',
  'mean',
  'validity',
  'countErrorBound',
  'sumErrorBound',
  'meanErrorBound',
  'histogram',
  'histogramErrorBound'
] as const;

function getWritableViews(props: GPUProgressiveAggregationProps): Record<string, GraphDataView> {
  return {
    ...Object.fromEntries(STATE_FIELDS.map(field => [`state.${field}`, props.state[field]])),
    ...Object.fromEntries(OUTPUT_FIELDS.map(field => [`output.${field}`, props.output[field]])),
    ...Object.fromEntries(
      STATUS_FIELDS.map(field => [`output.status.${field}`, props.output.status[field]])
    )
  };
}

function validateLayout(props: GPUProgressiveAggregationProps, id: string): void {
  const {
    populationRowCount,
    rowOffset,
    groupCount,
    binCount,
    keys,
    values,
    parameters,
    state,
    output
  } = props;
  validateRequirement(id, props.rowOrder === 'uniform-random', "rowOrder must be 'uniform-random'");
  validateCapacity(
    id,
    'populationRowCount',
    populationRowCount,
    0,
    MAXIMUM_PROGRESSIVE_POPULATION_ROW_COUNT
  );
  validateCapacity(id, 'groupCount', groupCount, 1, MAXIMUM_PROGRESSIVE_GROUP_COUNT);
  validateCapacity(id, 'binCount', binCount, 1, MAXIMUM_PROGRESSIVE_BIN_COUNT);
  const histogramCount = groupCount * binCount;
  validateCapacity(
    id,
    'groupCount * binCount',
    histogramCount,
    1,
    MAXIMUM_PROGRESSIVE_HISTOGRAM_COUNT
  );
  const layouts = [
    ['keys', keys, 'uint32', undefined],
    ['values', values, 'float32', keys?.length],
    ['parameters', parameters, 'uint32', binCount + 2],
    ['rowOffset', rowOffset, 'uint32', 1],
    ['state.progress', state.progress, 'uint32', 2],
    ['state.count', state.count, 'uint32', groupCount],
    ['state.fixedPointSum', state.fixedPointSum, 'uint32', groupCount * PROGRESSIVE_SUM_WORD_COUNT],
    ['state.histogram', state.histogram, 'uint32', histogramCount],
    ['output.rowCount', output.rowCount, 'uint32', 1],
    ['output.coverage', output.coverage, 'float32', 1],
    ['output.count', output.count, 'float32', groupCount],
    ['output.sum', output.sum, 'float32', groupCount],
    ['output.mean', output.mean, 'float32', groupCount],
    ['output.validity', output.validity, 'uint32', groupCount],
    ['output.countErrorBound', output.countErrorBound, 'float32', groupCount],
    ['output.sumErrorBound', output.sumErrorBound, 'float32', groupCount],
    ['output.meanErrorBound', output.meanErrorBound, 'float32', groupCount],
    ['output.histogram', output.histogram, 'float32', histogramCount],
    ['output.histogramErrorBound', output.histogramErrorBound, 'float32', histogramCount],
    ...STATUS_FIELDS.map(
      field => [`output.status.${field}`, output.status[field], 'uint32', 1] as const
    )
  ] as const;
  for (const [name, view, format, length] of layouts) {
    validateSinglePackedView(view, [format], `${id} ${name}`, id);
    if (length !== undefined) validateViewLength(id, name, view, length);
  }
  validateCapacity(id, 'keys.length', keys.length, 0, populationRowCount);
  const writableViews = getWritableViews(props);
  validateGraphOutputsDisjointFromInputs(id, writableViews, {keys, values, parameters, rowOffset});
  validateDisjointWritableViews(id, writableViews, {strictAlignedBindings: true});
  validateGraphOutputsDisjointFromInputs(
    id,
    {...output, ...output.status, status: undefined},
    state
  );
}

/**
 * Refines group count, sum, mean and fixed-bin histograms from consecutive batches of a uniform
 * random permutation supplied by the caller. Reuse the compiled graph for batches of the same
 * shape by writing keys, values and rowOffset before each submission. For a different shape,
 * import the same state buffers on another graph. Initialize the state to zero and submit
 * batches in permutation order on one queue.
 * A batch at an offset other than the next required offset is a no-op, including replay of a
 * previously accepted nonempty batch, or a batch outside the population. An empty batch publishes
 * the current prefix.
 *
 * Compile-time: view shapes, rowOrder, populationRowCount, groupCount and binCount. Per-frame:
 * keys, values and rowOffset. Parameter contents and population shape stay fixed across a stream.
 * Confidence applies simultaneously across groups, bins and prefixes under uniform sampling
 * without replacement, valid keys and values in the declared range. The mean guarantee
 * applies at prefixes where the group has an observation. Invalid rows invalidate the stream
 * until the caller clears all state. Completion publishes the full aggregates rounded to
 * float32, with zero sampling error. Empty groups have zero totals and an undefined mean.
 */
export class GPUProgressiveAggregation implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly props: GPUProgressiveAggregationProps;

  constructor(props: GPUProgressiveAggregationProps) {
    const input = captureConstructionFields(props, [
      'id',
      'populationRowCount',
      'rowOrder',
      'rowOffset',
      'groupCount',
      'binCount',
      'keys',
      'values',
      'parameters',
      'state',
      'output'
    ]);
    const id = input.id ?? 'progressive-aggregation';
    validateRequirement(
      id,
      input.state && typeof input.state === 'object',
      'state must be a map of packed views'
    );
    validateRequirement(
      id,
      input.output && typeof input.output === 'object',
      'output must be a map of packed views'
    );
    const output = captureConstructionFields(input.output, [...OUTPUT_FIELDS, 'status']);
    const status = output.status;
    validateRequirement(
      id,
      status && typeof status === 'object',
      'output.status must be a map of one-row uint32 views'
    );
    validateWritableStatusFields(id, status, STATUS_FIELDS);
    this.props = {
      ...input,
      state: captureConstructionFields(input.state, STATE_FIELDS),
      output: {...output, status: captureConstructionFields(status, STATUS_FIELDS)}
    };
    this.id = id;
    validateLayout(this.props, id);
    // The packed upstream counts each declare a clear and one accumulation node.
    const fixedPublicationNodes = 4;
    const nonemptyBatchNodes = 6;
    this.estimatedCommandNodeCount =
      fixedPublicationNodes + (input.keys.length > 0 ? nonemptyBatchNodes : 0);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props} = this;
    const {keys, values, rowOffset, parameters, groupCount, binCount} = props;
    const batchViews = {keys, values, rowOffset};
    const publishedViews = {parameters, ...getWritableViews(props)};
    if (keys.length === 0) {
      validateGraphViewsBelongToGraph(id, graph, Object.values(batchViews));
    }
    validateGraphChunkBindingRanges(
      graph,
      id,
      keys.length > 0 ? {...batchViews, ...publishedViews} : publishedViews
    );
    validateMaximumCount(
      id,
      'storage buffers per shader stage',
      keys.length > 0 ? 8 : 7,
      graph.device.limits.maxStorageBuffersPerShaderStage
    );
    if (keys.length > 0) {
      for (const [name, length] of [
        ['batch key scratch', keys.length],
        ['batch histogram scratch', groupCount * binCount]
      ] as const) {
        const byteLength = length * Uint32Array.BYTES_PER_ELEMENT;
        validateGPUStorageBindingByteLength(
          graph.device,
          id,
          name,
          byteLength,
          'reduce batch size or histogram table size'
        );
        validateMaximumCount(
          id,
          `${name} byteLength`,
          byteLength,
          graph.device.limits.maxBufferSize
        );
      }
    }
    return createProgressiveAggregationNodes(graph, id, props);
  }
}
