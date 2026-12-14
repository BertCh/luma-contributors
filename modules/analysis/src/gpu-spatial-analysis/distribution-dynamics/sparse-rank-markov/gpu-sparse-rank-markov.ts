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
  GPUCardinalityPort,
  GPUOverflowStatusPort
} from '../../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../../analysis-core/kernels/construction-snapshot';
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
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {validateGraphChunkBindingRanges} from '../../../analysis-core/kernels/graph-chunk-dispatch';
import {getLoadBalancedTileCount} from '../../../analysis-core/kernels/load-balanced-for-each';
import {
  GPU_RANK_MARKOV_MAXIMUM_PANEL_VALUES,
  GPU_RANK_MARKOV_MAXIMUM_PERIOD_COUNT,
  getRankMarkovSortedMaximumRows,
  type GPURankMarkovProps
} from '../gpu-rank-markov';
import {validateSpatialOutputViews} from '../../spatial-clustering/spatial-output-validation';
import {createRankMarkovRankNodes} from '../rank-markov-ranking';
import {
  getRankMarkovStateCount,
  GPU_RANK_MARKOV_PAIRWISE_MAXIMUM_ROWS,
  validateRankMarkovOptions
} from '../rank-markov-routes';
import {createRankMobilityNodes} from '../rank-markov-sorted';
import {createSparseRankMarkovTransitionNodes} from './sparse-rank-markov-transitions';

/** Upper bound for three radix sorts and their scans, one run-length encode, and panel kernels. */
const SPARSE_RANK_MARKOV_COMMAND_NODE_ALLOWANCE = 640;
/** Published GPUSort uses 256 observations per group and up to 16 buckets per radix digit. */
const RANK_SORT_WORKGROUP_SIZE = 256;
const RANK_SORT_BUCKET_COUNT = 16;
const WORD_BYTE_LENGTH = Uint32Array.BYTES_PER_ELEMENT;
/** The widest pass publishes three status words from the run keys and run count. */
const STATUS_STORAGE_BINDING_COUNT = 5;
/** Publishing ignored observations also binds the run lengths and the ignored destination. */
const IGNORED_STORAGE_BINDING_COUNT = 2;

export type GPUSparseRankMarkovOutput = Pick<
  GPURankMarkovProps['output'],
  'ranks' | 'mobility' | 'ignored'
> & {
  /** One offset per source state, plus the sentinel equal to status.count. Empty rows repeat offsets. */
  rowOffsets: GraphDataView<'uint32'>;
  /** Destination state for each stored entry, strictly increasing within each row. */
  columnIndices: GraphDataView<'uint32'>;
  /** Exact positive transition count per stored entry. Capacity equals columnIndices.length. */
  counts: GraphDataView<'uint32'>;
  /** count is the stored prefix length; requiredCount is the exact number of distinct observed pairs. */
  status: Required<GPUCardinalityPort> & GPUOverflowStatusPort;
};

export type GPUSparseRankMarkovProps = Omit<GPURankMarkovProps, 'output'> & {
  output: GPUSparseRankMarkovOutput;
};

/**
 * Observed Rank Markov counts in compressed sparse row (CSR) order. Uses the same period-major
 * panel, mask, ranking methods, tie order, missing-panel policies and state IDs as GPURankMarkov.
 * Geographic mode counts transitions between occupants of a fixed rank. Average ties use doubled
 * ranks and a state domain of 2 * rowCount - 1; ordinal modes use rowCount states.
 *
 * When capacity runs out, retains the lexicographically first (source, destination) pairs with
 * their full run counts. The two entry views are readable on [0, status.count); their tails are
 * untouched. A requirement-only query may use one shared zero-length view for both entry
 * destinations. Optional ignored counts reflect omitted observations under the panel policy,
 * independently of capacity.
 *
 * All options and view shapes are compile-time. Values and mask contents are per-frame.
 * Scratch is proportional to the panel length, with one output offset per state and one entry per
 * stored observed pair. Device binding limits still apply. Portable ordering assumes zero or normal
 * float32 observations and interpolation results, as in GPURankMarkov.
 */
export class GPUSparseRankMarkov implements GPUCommandNodeProducer {
  readonly id: string;
  readonly rowCount: number;
  readonly stateCount: number;
  readonly rankingMethod: 'pairwise' | 'sorted';
  readonly estimatedCommandNodeCount = SPARSE_RANK_MARKOV_COMMAND_NODE_ALLOWANCE;
  readonly props: GPUSparseRankMarkovProps;

  constructor(inputProps: GPUSparseRankMarkovProps) {
    const {output: outputInput, ...construction} = captureConstructionFields(inputProps, [
      'id',
      'values',
      'periodCount',
      'mask',
      'mode',
      'rankingMethod',
      'tieOrder',
      'missingPanel',
      'output'
    ]);
    const id = construction.id ?? 'sparse-rank-markov';
    this.id = id;
    validateRequirement(
      id,
      outputInput !== null && typeof outputInput === 'object',
      'output must contain the CSR and rank views'
    );
    const {status: statusInput, ...outputFields} = captureConstructionFields(outputInput, [
      'ranks',
      'mobility',
      'ignored',
      'rowOffsets',
      'columnIndices',
      'counts',
      'status'
    ]);
    validateRequirement(
      id,
      statusInput !== null && typeof statusInput === 'object',
      'output.status must contain count, requiredCount and overflow uint32 views'
    );
    const status = captureWritableStatusFields(id, statusInput, [
      'count',
      'requiredCount',
      'overflow'
    ]);
    const output = Object.freeze({...outputFields, status});
    const props = Object.freeze({...construction, output});
    this.props = props;
    validateRankMarkovOptions(id, props);
    const method = props.rankingMethod ?? 'auto';
    validateRequirement(
      id,
      method === 'auto' || method === 'pairwise' || method === 'sorted',
      `rankingMethod must be auto, pairwise or sorted; received ${String(method)}`
    );
    validateCapacity(id, 'periodCount', props.periodCount, 2, GPU_RANK_MARKOV_MAXIMUM_PERIOD_COUNT);
    validateSinglePackedView(props.values, ['float32'], `${id} values`, id);
    validateCapacity(
      id,
      'values.length',
      props.values.length,
      1,
      GPU_RANK_MARKOV_MAXIMUM_PANEL_VALUES
    );
    this.rowCount = props.values.length / props.periodCount;
    this.rankingMethod =
      method === 'pairwise' ||
      (method === 'auto' && this.rowCount <= GPU_RANK_MARKOV_PAIRWISE_MAXIMUM_ROWS)
        ? 'pairwise'
        : 'sorted';
    validateCapacity(
      id,
      'rowCount (values.length / periodCount)',
      this.rowCount,
      1,
      this.rankingMethod === 'pairwise'
        ? GPU_RANK_MARKOV_PAIRWISE_MAXIMUM_ROWS
        : getRankMarkovSortedMaximumRows(props.tieOrder)
    );
    this.stateCount = getRankMarkovStateCount(this.rowCount, props.tieOrder);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);

    validateSinglePackedView(output.columnIndices, ['uint32'], `${id} output.columnIndices`, id);
    validateCapacity(
      id,
      'output.columnIndices.length',
      output.columnIndices.length,
      0,
      GPU_RANK_MARKOV_MAXIMUM_PANEL_VALUES
    );
    for (const [name, view, format, length, optional] of [
      ['mask', props.mask, 'uint32', this.rowCount, true],
      ['output.ranks', output.ranks, 'uint32', props.values.length, false],
      ['output.rowOffsets', output.rowOffsets, 'uint32', this.stateCount + 1, false],
      ['output.counts', output.counts, 'uint32', output.columnIndices.length, false],
      ['output.mobility', output.mobility, 'float32', props.periodCount - 1, true],
      ['output.ignored', output.ignored, 'uint32', 1, true],
      ['output.status.count', status.count, 'uint32', 1, false],
      ['output.status.requiredCount', status.requiredCount, 'uint32', 1, false],
      ['output.status.overflow', status.overflow, 'uint32', 1, false]
    ] as const) {
      if (optional && view === undefined) continue;
      validateRequirement(
        id,
        view !== undefined && view !== null,
        `${name} must be one packed ${format} view`
      );
      validateSinglePackedView(view, [format], `${id} ${name}`, id);
      validateViewLength(id, name, view, length);
    }
    const outputs = getOutputViews(output);
    validateGraphOutputsDisjointFromInputs(id, outputs, {values: props.values, mask: props.mask});
    validateSpatialOutputViews(id, outputs, [
      {write: [status.count, status.requiredCount, status.overflow, output.ignored], read: []},
      {write: [output.rowOffsets], read: [status.count]},
      ...(output.columnIndices.length
        ? [{write: [output.columnIndices, output.counts], read: [status.count]}]
        : [])
    ]);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props, rowCount, stateCount} = this;
    const {output} = props;
    const storageBindingCount =
      STATUS_STORAGE_BINDING_COUNT + (output.ignored ? IGNORED_STORAGE_BINDING_COUNT : 0);
    const storageBindingLimit = graph.device.limits.maxStorageBuffersPerShaderStage;
    const statusPort = output.ignored ? 'output.status with output.ignored' : 'output.status';
    validateRequirement(
      id,
      storageBindingCount <= storageBindingLimit,
      `${statusPort} needs ${storageBindingCount} storage bindings (maxStorageBuffersPerShaderStage limit ${storageBindingLimit})`
    );
    validateGraphViewsBelongToGraph(id, graph, [output.columnIndices, output.counts]);
    validateGraphChunkBindingRanges(graph, id, {
      values: props.values,
      mask: props.mask,
      ...getOutputViews(output)
    });

    const transitionCount = props.values.length - rowCount;
    const largestSort = this.rankingMethod === 'sorted' ? props.values.length : transitionCount;
    for (const [name, words] of [
      ['complete case rows', rowCount],
      ['panel scratch', props.values.length],
      ['transition sort and run scratch', transitionCount],
      [
        'radix histogram',
        Math.ceil(largestSort / RANK_SORT_WORKGROUP_SIZE) * RANK_SORT_BUCKET_COUNT
      ],
      ['mobility offsets', output.mobility ? props.periodCount : 0],
      ['mobility totals', output.mobility ? 2 * (props.periodCount - 1) : 0],
      [
        'mobility tile carries',
        output.mobility ? 3 * getLoadBalancedTileCount(props.periodCount - 1, transitionCount) : 0
      ]
    ] as const) {
      const byteLength = words * WORD_BYTE_LENGTH;
      validateGPUStorageBindingByteLength(
        graph.device,
        id,
        name,
        byteLength,
        'reduce rowCount or periodCount'
      );
      validateMaximumCount(id, `${name} byteLength`, byteLength, graph.device.limits.maxBufferSize);
    }
    const scratchId = `${id}-internal`;
    const {nodes, classes} = createRankMarkovRankNodes(graph, scratchId, props, this.rankingMethod);
    nodes.push(
      ...createSparseRankMarkovTransitionNodes(
        graph,
        scratchId,
        classes,
        rowCount,
        stateCount,
        output
      ),
      ...createRankMobilityNodes(graph, scratchId, props)
    );
    return nodes;
  }
}

function getOutputViews(output: GPUSparseRankMarkovOutput) {
  return {
    'output.ranks': output.ranks,
    'output.mobility': output.mobility,
    'output.ignored': output.ignored,
    'output.rowOffsets': output.rowOffsets,
    'output.columnIndices': output.columnIndices.length ? output.columnIndices : undefined,
    'output.counts': output.counts.length ? output.counts : undefined,
    'output.status.count': output.status.count,
    'output.status.requiredCount': output.status.requiredCount,
    'output.status.overflow': output.status.overflow
  };
}
