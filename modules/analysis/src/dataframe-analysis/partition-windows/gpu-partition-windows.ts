// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPUCardinalityPort} from '../../analysis-core/contracts/status';
import {
  resolveGPUTemporalContext,
  type GPUTemporalContext
} from '../../analysis-core/contracts/temporal-context';
import {validateWritableImportHandles} from '../../analysis-core/counter-random-stream/validate-writable-import-handles';
import {getGraphViewBufferIdentity} from '../../analysis-core/graph-support/buffer-identity';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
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
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {getPartitionWindowNodes} from './partition-window-nodes';
import {
  PARTITION_WINDOW_PARAMETER_WORD_COUNT,
  PARTITION_WINDOW_PREFIX_WORD_COUNT,
  PARTITION_WINDOWS_ID,
  PARTITION_WINDOWS_MAXIMUM_ROW_COUNT
} from './partition-window-parameters';

const TIMESTAMP_FORMATS = ['float32', 'uint32x2'] as const;
// At this row cap a packed scan fits within eleven commands, including offset passes.
const SCAN_COMMAND_NODE_ALLOWANCE = 11;
// At most eight radix digits, each with histogram, scan and scatter, plus a key gather.
const SORT_COMMAND_NODE_ALLOWANCE = 1 + 8 * (2 + SCAN_COMMAND_NODE_ALLOWANCE);

/** Caller-owned columns in original input-row order. Any extra row capacity is untouched. */
export type GPUPartitionWindowsOutput = {
  /** One-based SQL rank, with gaps. Peers have the same partition and timestamp. */
  rank: GraphDataView<'uint32'>;
  /** Value at the requested preceding row, or NaN for SQL NULL. */
  lag: GraphDataView<'float32'>;
  /** Value at the requested following row, or NaN for SQL NULL. */
  lead: GraphDataView<'float32'>;
  /** Once-rounded inclusive running total, NaN for an empty frame, signed infinity on overflow. */
  sum: GraphDataView<'float32'>;
  /** Packed [lag, lead, sum] flags. Each is 1 for a finite result and 0 otherwise. */
  validity: GraphDataView<'uint32x3'>;
  /** One uint32 count of all written rows, including null and overflowing results. */
  status: Pick<GPUCardinalityPort, 'count'>;
};

/** Properties for {@link GPUPartitionWindows}. */
export type GPUPartitionWindowsProps = {
  /** Prefix for generated nodes and transient storage. Defaults to "partition-windows". */
  id?: string;
  /** One uint32 per row. The missing-key sentinel 0xffffffff forms the SQL NULL partition. */
  partitionIds: GraphDataView<'uint32'>;
  /** Float32 relative ticks or signed Int64 (low, high) words. Nonfinite floats are null. */
  timestamps: GraphDataView<(typeof TIMESTAMP_FORMATS)[number]>;
  /** Optional time-axis metadata matching the supplied encoding. */
  temporalContext?: GPUTemporalContext;
  /** Optional uint32 per timestamp. Zero makes the timestamp null, keeping the row in its partition. */
  timestampValidity?: GraphDataView<'uint32'>;
  /** One float32 observation per row. NaN and infinities are interpreted as SQL NULL. */
  values: GraphDataView<'float32'>;
  /** Optional uint32 per observation. Zero marks the value null and preserves its row position. */
  observationValidity?: GraphDataView<'uint32'>;
  /** Optional uint32 [lagOffset, leadOffset]. Both default to one in its absence. */
  parameters?: GraphDataView<'uint32'>;
  output: GPUPartitionWindowsOutput;
};

/**
 * Evaluates rank, lag, lead and a running total over one unsorted table. Timestamps sort
 * ascending with nulls last and signed zeros equal. Rank peers compare only timestamps within
 * their partition. Lag, lead and the total order peers by ascending original row index.
 * Lag and lead count null observations in their offsets. The total uses ROWS BETWEEN
 * UNBOUNDED PRECEDING AND CURRENT ROW and skips null observations. Each finite prefix is
 * accumulated exactly then rounded to binary32, independently of earlier prefix overflow.
 *
 * Compile-time: id, temporal context, view formats, lengths, layouts and optional-view
 * presence. Per-frame: the contents of partitionIds, timestamps, timestampValidity,
 * values, observationValidity and parameters. The output row index is the original input row index.
 */
export class GPUPartitionWindows implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly inputs: Omit<GPUPartitionWindowsProps, 'id' | 'temporalContext' | 'output'>;
  private readonly output: GPUPartitionWindowsOutput;

  constructor(props: GPUPartitionWindowsProps) {
    const {
      id = PARTITION_WINDOWS_ID,
      temporalContext,
      output,
      ...inputs
    } = captureConstructionFields(props, [
      'id',
      'temporalContext',
      'partitionIds',
      'timestamps',
      'timestampValidity',
      'values',
      'observationValidity',
      'parameters',
      'output'
    ]);
    this.id = id;
    this.inputs = inputs;
    const identity = {id, contributor: 'GPUPartitionWindows'};
    validateRequirement(
      id,
      Boolean(output),
      'output must supply rank, lag, lead, sum, validity and status'
    );
    const {status, ...rowOutputs} = captureConstructionFields(output, [
      'rank',
      'lag',
      'lead',
      'sum',
      'validity',
      'status'
    ]);
    validateRequirement(id, Boolean(status), 'output.status must supply count');
    this.output = {...rowOutputs, status: captureWritableStatusFields(id, status, ['count'])};

    const {timestamps, timestampValidity, partitionIds, values, observationValidity, parameters} =
      inputs;
    validateSinglePackedView(timestamps, TIMESTAMP_FORMATS, identity, 'timestamps');
    const rowCount = timestamps.length;
    validateCapacity(id, 'timestamps length', rowCount, 0, PARTITION_WINDOWS_MAXIMUM_ROW_COUNT);
    const wordMode = timestamps.format === 'uint32x2';
    if (temporalContext) {
      resolveGPUTemporalContext(`${id} temporalContext`, temporalContext, {
        encodings: [wordMode ? 'int64-words' : 'float32-relative']
      });
    }
    for (const [name, view, formats, length, optional] of [
      ['partitionIds', partitionIds, ['uint32'], rowCount, false],
      ['timestampValidity', timestampValidity, ['uint32'], rowCount, true],
      ['values', values, ['float32'], rowCount, false],
      ['observationValidity', observationValidity, ['uint32'], rowCount, true],
      ['parameters', parameters, ['uint32'], PARTITION_WINDOW_PARAMETER_WORD_COUNT, true]
    ] as const) {
      if (optional && view === undefined) continue;
      validateSinglePackedView(view!, formats, identity, name);
      validateViewLength(id, name, view!, length);
    }
    const outputs = this.getOutputViews();
    for (const [name, view, formats] of [
      ['output.rank', outputs['output.rank'], ['uint32']],
      ['output.lag', outputs['output.lag'], ['float32']],
      ['output.lead', outputs['output.lead'], ['float32']],
      ['output.sum', outputs['output.sum'], ['float32']],
      ['output.validity', outputs['output.validity'], ['uint32x3']]
    ] as const) {
      validateSinglePackedView(view, formats, identity, name);
      validateCapacity(
        id,
        `${name} length`,
        view.length,
        rowCount,
        PARTITION_WINDOWS_MAXIMUM_ROW_COUNT
      );
    }
    validateSinglePackedView(this.output.status.count, ['uint32'], identity, 'output.status.count');
    validateViewLength(id, 'output.status.count', this.output.status.count, 1);
    if (rowCount > 0) {
      validateDisjointWritableViews(id, outputs);
      validateWritableImportHandles(id, outputs, inputs);
      validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
    } else {
      // Only count is bound. Other columns may share its alignment window, but their live bytes
      // must survive the count write. Empty views reserve no logical bytes.
      const {'output.status.count': count, ...untouchedOutputs} = outputs;
      const countStorage = getWindowStorageIdentity(count);
      const countEnd = count.byteOffset + count.rowByteLength;
      for (const [name, view] of Object.entries({...inputs, ...untouchedOutputs})) {
        if (!view || view.length === 0 || getWindowStorageIdentity(view) !== countStorage) {
          continue;
        }
        const viewEnd = view.byteOffset + view.length * view.rowByteLength;
        validateRequirement(
          id,
          countEnd <= view.byteOffset || viewEnd <= count.byteOffset,
          `output.status.count and ${name} logical byte ranges must not overlap`
        );
      }
    }

    const sortPassCount = wordMode ? (timestampValidity ? 4 : 3) : 2;
    this.estimatedCommandNodeCount =
      rowCount === 0
        ? 1
        : 6 +
          sortPassCount * SORT_COMMAND_NODE_ALLOWANCE +
          2 * SCAN_COMMAND_NODE_ALLOWANCE +
          Math.ceil(Math.log2(rowCount));
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, inputs, output} = this;
    const rowCount = inputs.timestamps.length;
    const outputs = this.getOutputViews();
    if (rowCount === 0) {
      // Empty end-of-buffer slices are graph-owned but are never bound.
      validateGraphViewsBelongToGraph(id, graph, [
        ...Object.values(inputs),
        ...Object.values(outputs)
      ]);
      validateGraphChunkBindingRanges(graph, id, {'output.status.count': output.status.count});
    } else {
      validateGraphChunkBindingRanges(graph, id, {...inputs, ...outputs});
      const scratchByteLength =
        rowCount * PARTITION_WINDOW_PREFIX_WORD_COUNT * Uint32Array.BYTES_PER_ELEMENT;
      validateGPUStorageBindingByteLength(
        graph.device,
        id,
        'running-total scratch',
        scratchByteLength,
        'reduce the timestamp row count'
      );
      validateMaximumCount(
        id,
        'running-total scratch byteLength',
        scratchByteLength,
        graph.device.limits.maxBufferSize
      );
      const usesEightBindings =
        (inputs.timestamps.format === 'uint32x2' && inputs.timestampValidity) ||
        (inputs.observationValidity && inputs.parameters);
      validateMaximumCount(
        id,
        'window storage bindings',
        usesEightBindings ? 8 : 7,
        graph.device.limits.maxStorageBuffersPerShaderStage
      );
    }
    return getPartitionWindowNodes(graph, id, {...inputs, output});
  }

  private getOutputViews() {
    const {rank, lag, lead, sum, validity, status} = this.output;
    return {
      'output.rank': rank,
      'output.lag': lag,
      'output.lead': lead,
      'output.sum': sum,
      'output.validity': validity,
      'output.status.count': status.count
    };
  }
}

// Multiple default import wrappers can refer to the same native allocation.
function getWindowStorageIdentity(view: GraphDataView): object {
  const buffer = getGraphViewBufferIdentity(view);
  const handle = 'handle' in buffer ? buffer.handle : undefined;
  return (typeof handle === 'object' && handle !== null) || typeof handle === 'function'
    ? handle
    : buffer;
}
