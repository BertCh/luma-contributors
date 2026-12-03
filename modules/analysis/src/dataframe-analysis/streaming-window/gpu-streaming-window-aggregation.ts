// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandNode,
  GPUCommandNodeProducer,
  GraphDataView
} from '@luma.gl/graph/gpu-core';
import type {
  GPUCandidateStatusPort,
  GPUCompletenessStatusPort,
  GPUStatusScalar
} from '../../analysis-core/contracts/status';
import {
  resolveGPUTemporalContext,
  type GPUTemporalContext
} from '../../analysis-core/contracts/temporal-context';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateGraphOutputsDisjointFromInputs,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {createStreamingWindowNodes} from './streaming-window-kernels';
import {
  GPU_STREAMING_WINDOW_AGGREGATION_PARAMETER_LENGTH,
  GPU_STREAMING_WINDOW_AGGREGATION_SUMMARY_WORD_COUNT,
  STREAMING_WINDOW_AGGREGATION_ID
} from './streaming-window-parameters';

/** Bounds the number of group invocations and keeps the packed group-major indices in uint32. */
const MAXIMUM_GROUP_COUNT = 65536;
/** Bounds the serial batch walk in each invocation. */
const MAXIMUM_BATCH_ROW_CAPACITY = 256;
/** Bounds the serial expiration walk in each invocation. */
const MAXIMUM_RESIDENT_ROW_CAPACITY = 256;
/** Publication binds state summary, window and the six statistic columns. */
const REQUIRED_STORAGE_BINDING_COUNT = 8;

const STATUS_FIELDS = ['complete', 'candidateOverflow', 'validity'] as const;

/** Caller-owned persistent state. Use the same buffer contents for successive updates. */
export type GPUStreamingWindowAggregationState = {
  /**
   * groupCount * residentRowCapacity rows. Each occupied slot holds timestamp low/high
   * and the signed value bit pattern. Unoccupied slots have unspecified contents.
   */
  rows: GraphDataView<'uint32x3'>;
  /**
   * groupCount * GPU_STREAMING_WINDOW_AGGREGATION_SUMMARY_WORD_COUNT words, managed by the
   * contributor. Per group: count, sum (3), sum of squares (3), minimum, maximum, earliest time (2).
   */
  summary: GraphDataView<'uint32'>;
  /**
   * Five words: last committed start and end (low, high pairs), then initialized. Clear the last
   * word to zero before the first update of a new stream. Uninitialized summary/rows may be stale.
   */
  window: GraphDataView<'uint32'>;
};

/** Scalar status for the requested frame. Rejection preserves the last committed state. */
export type GPUStreamingWindowAggregationStatus = Required<
  Pick<GPUCompletenessStatusPort, 'complete'> & Pick<GPUCandidateStatusPort, 'candidateOverflow'>
> & {
  /**
   * One when window and batch inputs are usable, even when capacity prevents committing them.
   * Zero on a reversed/rewound window, a missing initial reset, a malformed reset or batch
   * count, or an unmasked active row after end.
   */
  validity: GPUStatusScalar;
};

/** One row per dense group in every statistic column. */
export type GPUStreamingWindowAggregationOutput = {
  count: GraphDataView<'uint32'>;
  /** Signed 96-bit two's-complement integer, low word first. */
  sum: GraphDataView<'uint32x3'>;
  /** Unsigned 96-bit integer, low word first. */
  sumOfSquares: GraphDataView<'uint32x3'>;
  /** Zero when validity is zero. */
  minimum: GraphDataView<'sint32'>;
  /** Zero when validity is zero. */
  maximum: GraphDataView<'sint32'>;
  /** One when the committed group has at least one row. */
  validity: GraphDataView<'uint32'>;
  /**
   * complete certifies that all groups reflect the requested update. candidateOverflow marks
   * a group whose eligible post-update count exceeds residentRowCapacity when it can be checked.
   * When complete is zero, the statistics describe the last committed window, or an empty
   * result when the stream has never committed.
   */
  status: GPUStreamingWindowAggregationStatus;
};

export type GPUStreamingWindowAggregationProps = {
  id?: string;
  groupCount: number;
  batchRowCapacity: number;
  residentRowCapacity: number;
  temporalContext: GPUTemporalContext;
  /** groupCount * batchRowCapacity rows, in dense group-major order with a fixed group stride. */
  timestamps: GraphDataView<'uint32x2'>;
  /** Full-range signed integer observations with the same layout as timestamps. */
  values: GraphDataView<'sint32'>;
  /** One prefix length in [0, batchRowCapacity] per group. Use all zeros for expiration-only. */
  batchRowCounts: GraphDataView<'uint32'>;
  /** Optional uint32 mask aligned with values. Zero skips any row in the active prefix. */
  mask?: GraphDataView<'uint32'>;
  /** Five uint32 words from getGPUStreamingWindowAggregationParameterValues. */
  parameters: GraphDataView<'uint32'>;
  state: GPUStreamingWindowAggregationState;
  output: GPUStreamingWindowAggregationOutput;
};

/**
 * Maintains exact grouped statistics over a forward-moving inclusive Int64 time window. Within a
 * batch, rows may be in any time order. Unmasked rows older than start are ignored; rows after end
 * reject the batch. Every accepted row is a new observation, including equal row timestamps. Both
 * edges must be nondecreasing between commits, except when resetting.
 *
 * Per-frame: contents of input, state, and output views. Compile-time: group count, capacities,
 * temporal context, view layouts and optional mask presence. Replay with the same persistent
 * state and update the inputs between submissions. Sequence submissions that share state, and
 * keep all three state buffers together without modifying their contents between updates.
 */
export class GPUStreamingWindowAggregation implements GPUCommandNodeProducer {
  readonly id: string;
  readonly props: Readonly<GPUStreamingWindowAggregationProps>;
  private readonly views: Readonly<Record<string, GraphDataView>>;

  constructor(props: GPUStreamingWindowAggregationProps) {
    const captured = captureConstructionFields(props, [
      'id',
      'groupCount',
      'batchRowCapacity',
      'residentRowCapacity',
      'temporalContext',
      'timestamps',
      'values',
      'batchRowCounts',
      'mask',
      'parameters',
      'state',
      'output'
    ]);
    const id = captured.id ?? STREAMING_WINDOW_AGGREGATION_ID;
    this.id = id;
    validateCapacity(id, 'groupCount', captured.groupCount, 1, MAXIMUM_GROUP_COUNT);
    validateCapacity(
      id,
      'batchRowCapacity',
      captured.batchRowCapacity,
      1,
      MAXIMUM_BATCH_ROW_CAPACITY
    );
    validateCapacity(
      id,
      'residentRowCapacity',
      captured.residentRowCapacity,
      1,
      MAXIMUM_RESIDENT_ROW_CAPACITY
    );
    validateRequirement(
      id,
      typeof captured.temporalContext === 'object' && captured.temporalContext !== null,
      'temporalContext must describe Int64 times'
    );
    const context = captureConstructionFields(captured.temporalContext, [
      'encoding',
      'unit',
      'epoch',
      'timeZone',
      'axis'
    ]);
    // Window membership uses absolute order only; axis spacing and the time zone are descriptive.
    const axis = context.axis;
    const axisKind = axis?.kind;
    const axisStep = axisKind === 'regular' && 'step' in axis ? axis.step : undefined;
    const temporalContext = Object.freeze({
      ...context,
      axis:
        axisKind === 'regular'
          ? Object.freeze({
              kind: axisKind,
              step:
                typeof axisStep === 'object' && axisStep !== null
                  ? captureConstructionFields(axisStep, ['calendarUnit', 'interval'])
                  : axisStep!
            })
          : Object.freeze({kind: axisKind})
    });
    resolveGPUTemporalContext(id, temporalContext, {encodings: ['int64-words']});

    validateRequirement(
      id,
      typeof captured.state === 'object' && captured.state !== null,
      'state must supply persistent rows, summary and window'
    );
    validateRequirement(
      id,
      typeof captured.output === 'object' && captured.output !== null,
      'output must supply the statistics and status views'
    );
    const state = captureConstructionFields(captured.state, ['rows', 'summary', 'window']);
    const output = captureConstructionFields(captured.output, [
      'count',
      'sum',
      'sumOfSquares',
      'minimum',
      'maximum',
      'validity',
      'status'
    ]);
    validateRequirement(
      id,
      typeof output.status === 'object' && output.status !== null,
      'output.status must supply complete, candidateOverflow and validity'
    );
    const identity = {id, contributor: 'GPUStreamingWindowAggregation'};
    const status = captureWritableStatusFields(identity, output.status, STATUS_FIELDS);
    this.props = Object.freeze({
      ...captured,
      temporalContext,
      state,
      output: Object.freeze({...output, status})
    });

    const {groupCount, batchRowCapacity, residentRowCapacity} = captured;
    const batchLength = groupCount * batchRowCapacity;
    const definition = [
      ['timestamps', captured.timestamps, 'uint32x2', batchLength],
      ['values', captured.values, 'sint32', batchLength],
      ['batchRowCounts', captured.batchRowCounts, 'uint32', groupCount],
      [
        'parameters',
        captured.parameters,
        'uint32',
        GPU_STREAMING_WINDOW_AGGREGATION_PARAMETER_LENGTH
      ],
      ['state.rows', state.rows, 'uint32x3', groupCount * residentRowCapacity],
      [
        'state.summary',
        state.summary,
        'uint32',
        groupCount * GPU_STREAMING_WINDOW_AGGREGATION_SUMMARY_WORD_COUNT
      ],
      ['state.window', state.window, 'uint32', GPU_STREAMING_WINDOW_AGGREGATION_PARAMETER_LENGTH],
      ['output.count', output.count, 'uint32', groupCount],
      ['output.sum', output.sum, 'uint32x3', groupCount],
      ['output.sumOfSquares', output.sumOfSquares, 'uint32x3', groupCount],
      ['output.minimum', output.minimum, 'sint32', groupCount],
      ['output.maximum', output.maximum, 'sint32', groupCount],
      ['output.validity', output.validity, 'uint32', groupCount],
      ['output.status.complete', status.complete, 'uint32', 1],
      ['output.status.candidateOverflow', status.candidateOverflow, 'uint32', 1],
      ['output.status.validity', status.validity, 'uint32', 1]
    ] as const;
    for (const [name, view, format, length] of definition) {
      validateSinglePackedView(view, [format], identity, name);
      validateViewLength(id, name, view, length);
      if (name.startsWith('state.')) {
        validateRequirement(id, !view.buffer.transient, `${name} must use a persistent buffer`);
      }
    }
    if (captured.mask !== undefined) {
      validateSinglePackedView(captured.mask, ['uint32'], identity, 'mask');
      validateViewLength(id, 'mask', captured.mask, batchLength);
    }

    const inputs = {
      timestamps: captured.timestamps,
      values: captured.values,
      batchRowCounts: captured.batchRowCounts,
      parameters: captured.parameters,
      ...(captured.mask ? {mask: captured.mask} : {})
    };
    const stateViews = {
      'state.rows': state.rows,
      'state.summary': state.summary,
      'state.window': state.window
    };
    const outputs = Object.fromEntries(
      definition
        .filter(([name]) => name.startsWith('output.'))
        .map(([name, view]) => [name, view] as const)
    );
    const writable = {...stateViews, ...outputs};
    validateGraphOutputsDisjointFromInputs(id, writable, inputs);
    validateGraphOutputsDisjointFromInputs(id, outputs, stateViews);
    validateDisjointWritableViews(id, writable);
    this.views = {...inputs, ...writable};
  }

  getCommandNodes<Parameters>(graph: GPUCommandGraph<Parameters>): GPUCommandNode<Parameters>[] {
    validateMaximumCount(
      this.id,
      'storage bindings',
      REQUIRED_STORAGE_BINDING_COUNT,
      graph.device.limits.maxStorageBuffersPerShaderStage,
      'maxStorageBuffersPerShaderStage'
    );
    validateGraphChunkBindingRanges(graph, this.id, this.views);
    return createStreamingWindowNodes(graph, this.id, this.props);
  }
}
