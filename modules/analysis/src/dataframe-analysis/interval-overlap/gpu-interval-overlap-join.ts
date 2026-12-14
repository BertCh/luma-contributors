// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPUCompactPairPort} from '../../analysis-core/contracts/ports';
import type {
  GPUCompletenessStatusPort,
  GPUInvalidStatusPort
} from '../../analysis-core/contracts/status';
import {
  resolveGPUTemporalContext,
  type GPUTemporalContext
} from '../../analysis-core/contracts/temporal-context';
import {validateWritableImportHandles} from '../../analysis-core/counter-random-stream/validate-writable-import-handles';
import {
  captureConstructionFields,
  captureWritableStatusFields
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
import {getIntervalOverlapJoinNodes} from './interval-overlap-nodes';
import {
  INTERVAL_OVERLAP_JOIN_COMMAND_NODE_ALLOWANCE,
  INTERVAL_OVERLAP_JOIN_ID,
  INTERVAL_OVERLAP_JOIN_MAXIMUM_PAIR_CAPACITY,
  INTERVAL_OVERLAP_JOIN_MAXIMUM_ROW_COUNT,
  INTERVAL_OVERLAP_JOIN_OPERATION,
  INTERVAL_OVERLAP_JOIN_STATUS_FIELDS
} from './interval-overlap-parameters';

/** One uint32 row per status destination. Diagnostics count original rows across both tables. */
export type GPUIntervalOverlapJoinStatus = Required<
  Pick<GPUCompactPairPort['status'], 'count' | 'requiredCount' | 'overflow'> &
    GPUCompletenessStatusPort &
    GPUInvalidStatusPort
> & {
  /** Rows whose mask is zero, including missing endpoints. Counted before inspecting endpoints. */
  maskedCount: GraphDataView<'uint32'>;
  /** Unmasked rows with start equal to end. */
  emptyCount: GraphDataView<'uint32'>;
  /** Unmasked rows with start after end. */
  invalidCount: GraphDataView<'uint32'>;
  /** Number of usable overlap pairs before truncation, saturated at 0xffffffff. */
  requiredCount: GraphDataView<'uint32'>;
  /** One when every pair between usable intervals was written, including an empty result. */
  complete: GraphDataView<'uint32'>;
};

/**
 * Caller-owned pair arrays of equal capacity. The two row columns index the original tables.
 * All pair columns are readable only below status.count. The join leaves the tail untouched.
 */
export type GPUIntervalOverlapJoinOutput = Pick<GPUCompactPairPort, 'leftRows' | 'rightRows'> & {
  /** Optional original left identity per pair, copied from leftSourceIds. */
  leftIds?: GraphDataView<'uint32'>;
  /** Optional original right identity per pair, copied from rightSourceIds. */
  rightIds?: GraphDataView<'uint32'>;
  status: GPUIntervalOverlapJoinStatus;
};

/** Properties for {@link GPUIntervalOverlapJoin}. */
export type GPUIntervalOverlapJoinProps = {
  /** Unique graph ID prefix. Defaults to 'interval-overlap-join'. */
  id?: string;
  /** Inclusive left starts, packed signed Int64 as uint32x2 (low word, high word). */
  leftStarts: GraphDataView<'uint32x2'>;
  /** Exclusive left ends, in the same encoding and row order as leftStarts. */
  leftEnds: GraphDataView<'uint32x2'>;
  /** Inclusive right starts, in the same encoding as leftStarts. */
  rightStarts: GraphDataView<'uint32x2'>;
  /** Exclusive right ends, in the same encoding and row order as rightStarts. */
  rightEnds: GraphDataView<'uint32x2'>;
  /** Optional common time context. All endpoints must already share its tick unit and epoch. */
  temporalContext?: GPUTemporalContext;
  /** Optional row masks. Use zero when either endpoint is missing. Nonzero keeps the row. */
  leftMask?: GraphDataView<'uint32'>;
  rightMask?: GraphDataView<'uint32'>;
  /** Optional opaque identities. Supply each together with its matching output column. */
  leftSourceIds?: GraphDataView<'uint32'>;
  rightSourceIds?: GraphDataView<'uint32'>;
  output: GPUIntervalOverlapJoinOutput;
};

/**
 * Inner join of signed Int64 intervals with fixed half-open semantics `[start, end)`.
 * Both sides may be unsorted. Missing, empty and reversed intervals are excluded and counted.
 *
 * Each pair belongs to its earlier-starting interval, with the left side owning equal starts.
 * Emit left owners in original row order, then right owners in original row order. Within an
 * owner, emit opposite rows by start time, with original row order breaking ties. A short output
 * receives the first pairs in this order and reports overflow. Zero capacity counts pairs only.
 *
 * Compile-time: ID, time context, packed layouts, row counts, pair capacity and optional port
 * presence. Per-frame: endpoint words, masks and source ID contents. Graph scratch is transient.
 */
export class GPUIntervalOverlapJoin implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly inputs: Readonly<
    Omit<GPUIntervalOverlapJoinProps, 'id' | 'output' | 'temporalContext'>
  >;
  private readonly output: GPUIntervalOverlapJoinOutput;

  constructor(props: GPUIntervalOverlapJoinProps) {
    const {
      id = INTERVAL_OVERLAP_JOIN_ID,
      output,
      temporalContext,
      ...inputs
    } = captureConstructionFields(props, [
      'id',
      'output',
      'temporalContext',
      'leftStarts',
      'leftEnds',
      'rightStarts',
      'rightEnds',
      'leftMask',
      'rightMask',
      'leftSourceIds',
      'rightSourceIds'
    ]);
    this.id = id;
    const identity = {id, contributor: INTERVAL_OVERLAP_JOIN_OPERATION};
    validateRequirement(
      id,
      typeof output === 'object' && output !== null && !Array.isArray(output),
      'output must be a record with leftRows, rightRows and status'
    );
    const {status, ...pairOutputs} = captureConstructionFields(output, [
      'leftRows',
      'rightRows',
      'leftIds',
      'rightIds',
      'status'
    ]);
    validateRequirement(
      id,
      typeof status === 'object' && status !== null && !Array.isArray(status),
      'output.status must be a record with all seven status views'
    );
    this.inputs = inputs;
    this.output = {
      ...pairOutputs,
      status: captureWritableStatusFields(id, status, INTERVAL_OVERLAP_JOIN_STATUS_FIELDS)
    };

    for (const [name, view] of [
      ['leftStarts', inputs.leftStarts],
      ['leftEnds', inputs.leftEnds],
      ['rightStarts', inputs.rightStarts],
      ['rightEnds', inputs.rightEnds]
    ] as const) {
      validateSinglePackedView(view, ['uint32x2'], identity, name);
    }
    const leftCount = inputs.leftStarts.length;
    const rightCount = inputs.rightStarts.length;
    validateCapacity(
      id,
      'leftStarts length',
      leftCount,
      0,
      INTERVAL_OVERLAP_JOIN_MAXIMUM_ROW_COUNT
    );
    validateCapacity(
      id,
      'rightStarts length',
      rightCount,
      0,
      INTERVAL_OVERLAP_JOIN_MAXIMUM_ROW_COUNT
    );
    validateViewLength(id, 'leftEnds', inputs.leftEnds, leftCount);
    validateViewLength(id, 'rightEnds', inputs.rightEnds, rightCount);
    if (temporalContext !== undefined) {
      validateRequirement(
        id,
        Boolean(temporalContext),
        'temporalContext must describe int64-words times'
      );
      resolveGPUTemporalContext(`${id} temporalContext`, temporalContext, {
        encodings: ['int64-words']
      });
    }

    for (const [name, view, length] of [
      ['leftMask', inputs.leftMask, leftCount],
      ['rightMask', inputs.rightMask, rightCount],
      ['leftSourceIds', inputs.leftSourceIds, leftCount],
      ['rightSourceIds', inputs.rightSourceIds, rightCount]
    ] as const) {
      if (view === undefined) continue;
      validateSinglePackedView(view, ['uint32'], identity, name);
      validateViewLength(id, name, view, length);
    }
    validateRequirement(
      id,
      (inputs.leftSourceIds !== undefined) === (pairOutputs.leftIds !== undefined),
      'leftSourceIds and output.leftIds must be supplied together'
    );
    validateRequirement(
      id,
      (inputs.rightSourceIds !== undefined) === (pairOutputs.rightIds !== undefined),
      'rightSourceIds and output.rightIds must be supplied together'
    );

    validateSinglePackedView(pairOutputs.leftRows, ['uint32'], identity, 'output.leftRows');
    const pairCapacity = pairOutputs.leftRows.length;
    validateCapacity(
      id,
      'output.leftRows length',
      pairCapacity,
      0,
      INTERVAL_OVERLAP_JOIN_MAXIMUM_PAIR_CAPACITY
    );
    for (const [name, view, optional] of [
      ['output.rightRows', pairOutputs.rightRows, false],
      ['output.leftIds', pairOutputs.leftIds, true],
      ['output.rightIds', pairOutputs.rightIds, true]
    ] as const) {
      if (optional && view === undefined) continue;
      validateSinglePackedView(view!, ['uint32'], identity, name);
      validateViewLength(id, name, view!, pairCapacity);
    }
    for (const field of INTERVAL_OVERLAP_JOIN_STATUS_FIELDS) {
      const view = this.output.status[field];
      const name = `output.status.${field}`;
      validateSinglePackedView(view, ['uint32'], identity, name);
      validateViewLength(id, name, view, 1);
    }

    const outputViews = {...this.getPairOutputViews(), ...this.getStatusOutputViews()};
    const writableViews = Object.fromEntries(
      Object.entries(outputViews).filter(([, view]) => view && view.length > 0)
    );
    validateDisjointWritableViews(id, writableViews);
    validateWritableImportHandles(id, writableViews, inputs);
    validateGraphOutputsDisjointFromInputs(id, writableViews, inputs);
    this.estimatedCommandNodeCount = INTERVAL_OVERLAP_JOIN_COMMAND_NODE_ALLOWANCE;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, inputs, output} = this;
    const {
      leftStarts,
      leftEnds,
      leftMask,
      rightStarts,
      rightEnds,
      rightMask,
      leftSourceIds,
      rightSourceIds
    } = inputs;
    const pairViews = this.getPairOutputViews();
    const statusViews = this.getStatusOutputViews();
    validateGraphViewsBelongToGraph(
      id,
      graph,
      Object.values({...inputs, ...pairViews, ...statusViews})
    );

    const leftCount = leftStarts.length;
    const rightCount = rightStarts.length;
    const hasBothSides = leftCount > 0 && rightCount > 0;
    const writesPairs = hasBothSides && output.leftRows.length > 0;
    // A nonempty side is classified even when its opposite side is empty. The pair destinations
    // and source IDs are bound only when the graph has a materialization pass.
    validateGraphChunkBindingRanges(graph, id, {
      ...statusViews,
      ...(leftCount > 0 ? {leftStarts, leftEnds, leftMask} : {}),
      ...(rightCount > 0 ? {rightStarts, rightEnds, rightMask} : {}),
      ...(writesPairs ? {...pairViews, leftSourceIds, rightSourceIds} : {})
    });

    const rowCount = leftCount + rightCount;
    // The widest per-side scratch stores two key words per sorted start. A combined scan or
    // diagnostic column stores one word per input row. Primitive scratch bindings are smaller.
    const scratchByteLength =
      (hasBothSides ? Math.max(rowCount, 2 * Math.max(leftCount, rightCount)) : rowCount) *
      Uint32Array.BYTES_PER_ELEMENT;
    if (scratchByteLength > 0) {
      validateGPUStorageBindingByteLength(
        graph.device,
        id,
        'interval join scratch',
        scratchByteLength,
        'reduce interval rows'
      );
      validateMaximumCount(
        id,
        'interval join scratch byteLength',
        scratchByteLength,
        graph.device.limits.maxBufferSize
      );
    }
    return getIntervalOverlapJoinNodes(graph, id, inputs, output);
  }

  private getPairOutputViews() {
    const {leftRows, rightRows, leftIds, rightIds} = this.output;
    return {
      'output.leftRows': leftRows,
      'output.rightRows': rightRows,
      'output.leftIds': leftIds,
      'output.rightIds': rightIds
    };
  }

  private getStatusOutputViews() {
    return Object.fromEntries(
      INTERVAL_OVERLAP_JOIN_STATUS_FIELDS.map(field => [
        `output.status.${field}`,
        this.output.status[field]
      ])
    );
  }
}
