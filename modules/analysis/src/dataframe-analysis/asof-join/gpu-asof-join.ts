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
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {validateWritableImportHandles} from '../../analysis-core/counter-random-stream/validate-writable-import-handles';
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
import {getAsOfJoinNodes} from './asof-join-nodes';
import {AS_OF_JOIN_ID, AS_OF_JOIN_MAXIMUM_ROW_COUNT} from './asof-join-parameters';

const TIME_FORMATS = ['float32', 'uint32x2'] as const;
// One packed GPUScan needs at most four level passes and three offset passes at this row cap.
const SCAN_COMMAND_NODE_ALLOWANCE = 11;
// A packed GPUSort uses up to eight radix digits, each with a histogram, scan and scatter.
const SORT_COMMAND_NODE_ALLOWANCE = 8 * (2 + SCAN_COMMAND_NODE_ALLOWANCE);

/**
 * Caller-owned, left-aligned outputs. Extra row capacity is left untouched.
 * Outputs can share an imported buffer through one graph handle with disjoint aligned bindings.
 */
export type GPUAsOfJoinOutput = {
  /** Right input row index, or `0xffffffff` on a miss. The left row is the output row index. */
  rightRows: GraphDataView<'uint32'>;
  /** 1 for a match, 0 for a miss, including masked or missing left keys. */
  validity: GraphDataView<'uint32'>;
  /** Optional copy of every left source ID, including unmatched and masked left rows. */
  leftIds?: GraphDataView<'uint32'>;
  /** Optional right source ID, or `0xffffffff` on a miss. Validity disambiguates that ID. */
  rightIds?: GraphDataView<'uint32'>;
  /** One uint32 count of all written left rows, including misses. */
  status: Pick<GPUCardinalityPort, 'count'>;
};

/** Properties for {@link GPUAsOfJoin}. */
export type GPUAsOfJoinProps = {
  /** Prefix for generated graph nodes and transient views. Defaults to 'as-of-join'. */
  id?: string;
  /** Left times: float32 relative ticks, or signed Int64 words in (low, high) storage order. */
  leftTimestamps: GraphDataView<(typeof TIME_FORMATS)[number]>;
  /**
   * Same format, unit and origin as the left times. Eligible right rows must be nondecreasing
   * by timestamp within each group, or across the whole view for ungrouped input. Groups may
   * be interleaved in timestamp order.
   */
  rightTimestamps: GPUAsOfJoinProps['leftTimestamps'];
  /** Optional common time context. Both inputs and the tolerance already use its unit and origin. */
  temporalContext?: GPUTemporalContext;
  /** Packed uint32 group IDs, supplied on both sides or neither. `0xffffffff` means missing. */
  leftGroupIds?: GraphDataView<'uint32'>;
  rightGroupIds?: GraphDataView<'uint32'>;
  /** Optional packed uint32 masks. Zero excludes a row. Masks encode null Int64 keys. */
  leftMask?: GraphDataView<'uint32'>;
  rightMask?: GraphDataView<'uint32'>;
  /** Optional opaque uint32 source identities. Supply each together with its matching output. */
  leftSourceIds?: GraphDataView<'uint32'>;
  rightSourceIds?: GraphDataView<'uint32'>;
  /**
   * Optional inclusive tolerance. One float32 for scalar times or two uint32 words (low, high)
   * for Int64 times. Use getGPUAsOfJoinParameterValues. Omit for an unbounded lookup.
   */
  parameters?: GraphDataView<'float32' | 'uint32'>;
  output: GPUAsOfJoinOutput;
};

/**
 * Finds the last eligible right row in the same group at or before each left timestamp. The
 * last eligible right input row wins duplicate ties. Nonfinite scalar times are missing, and
 * signed zeros compare equal. Left rows can arrive in any order.
 *
 * Tolerance compares the exact difference of encoded timestamps against the encoded duration.
 * Invalid float tolerances yield misses. Right ordering is a caller precondition.
 *
 * Compile-time: ID, time format/context, view layouts and lengths, and which optional ports
 * are present. Per-frame: all input contents, including the tolerance and masks.
 */
export class GPUAsOfJoin implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly inputs: Omit<GPUAsOfJoinProps, 'id' | 'temporalContext' | 'output'>;
  private readonly output: GPUAsOfJoinOutput;

  constructor(props: GPUAsOfJoinProps) {
    const {
      id = AS_OF_JOIN_ID,
      output,
      temporalContext,
      ...inputs
    } = captureConstructionFields(props, [
      'id',
      'output',
      'temporalContext',
      'leftTimestamps',
      'rightTimestamps',
      'leftGroupIds',
      'rightGroupIds',
      'leftMask',
      'rightMask',
      'leftSourceIds',
      'rightSourceIds',
      'parameters'
    ]);
    this.id = id;
    const identity = {id, contributor: 'GPUAsOfJoin'};
    validateRequirement(id, Boolean(output), 'output must supply rightRows, validity and status');
    const {status, ...rowOutputs} = captureConstructionFields(output, [
      'rightRows',
      'validity',
      'leftIds',
      'rightIds',
      'status'
    ]);
    validateRequirement(id, Boolean(status), 'output.status must supply count');
    this.inputs = inputs;
    this.output = {...rowOutputs, status: captureWritableStatusFields(id, status, ['count'])};

    const {leftTimestamps, rightTimestamps, parameters} = inputs;
    validateSinglePackedView(leftTimestamps, TIME_FORMATS, identity, 'leftTimestamps');
    const format = leftTimestamps.format;
    validateSinglePackedView(rightTimestamps, [format], identity, 'rightTimestamps');
    const leftCount = leftTimestamps.length;
    const rightCount = rightTimestamps.length;
    validateCapacity(id, 'leftTimestamps length', leftCount, 0, AS_OF_JOIN_MAXIMUM_ROW_COUNT);
    validateCapacity(id, 'rightTimestamps length', rightCount, 0, AS_OF_JOIN_MAXIMUM_ROW_COUNT);
    const wordMode = format === 'uint32x2';
    if (temporalContext) {
      resolveGPUTemporalContext(`${id} temporalContext`, temporalContext, {
        encodings: [wordMode ? 'int64-words' : 'float32-relative']
      });
    }
    validateRequirement(
      id,
      Boolean(inputs.leftGroupIds) === Boolean(inputs.rightGroupIds),
      'leftGroupIds and rightGroupIds must be supplied together'
    );
    validateRequirement(
      id,
      Boolean(inputs.leftSourceIds) === Boolean(rowOutputs.leftIds),
      'leftSourceIds and output.leftIds must be supplied together'
    );
    validateRequirement(
      id,
      Boolean(inputs.rightSourceIds) === Boolean(rowOutputs.rightIds),
      'rightSourceIds and output.rightIds must be supplied together'
    );
    for (const [name, view, length] of [
      ['leftGroupIds', inputs.leftGroupIds, leftCount],
      ['rightGroupIds', inputs.rightGroupIds, rightCount],
      ['leftMask', inputs.leftMask, leftCount],
      ['rightMask', inputs.rightMask, rightCount],
      ['leftSourceIds', inputs.leftSourceIds, leftCount],
      ['rightSourceIds', inputs.rightSourceIds, rightCount]
    ] as const) {
      if (view === undefined) continue;
      validateSinglePackedView(view, ['uint32'], identity, name);
      validateViewLength(id, name, view, length);
    }
    if (parameters !== undefined) {
      validateSinglePackedView(
        parameters,
        [wordMode ? 'uint32' : 'float32'],
        identity,
        'parameters'
      );
      validateViewLength(id, 'parameters', parameters, wordMode ? 2 : 1);
    }
    for (const [name, view, optional] of [
      ['output.rightRows', rowOutputs.rightRows, false],
      ['output.validity', rowOutputs.validity, false],
      ['output.leftIds', rowOutputs.leftIds, true],
      ['output.rightIds', rowOutputs.rightIds, true]
    ] as const) {
      if (optional && view === undefined) continue;
      validateSinglePackedView(view!, ['uint32'], identity, name);
      validateCapacity(id, `${name} length`, view!.length, leftCount, AS_OF_JOIN_MAXIMUM_ROW_COUNT);
    }
    validateSinglePackedView(this.output.status.count, ['uint32'], identity, 'output.status.count');
    validateViewLength(id, 'output.status.count', this.output.status.count, 1);
    const active = this.getActivePorts();
    validateDisjointWritableViews(id, active.outputs);
    validateWritableImportHandles(id, active.outputs, active.inputs);
    validateGraphOutputsDisjointFromInputs(id, active.outputs, active.inputs);
    const indexNodeAllowance = inputs.rightGroupIds
      ? SORT_COMMAND_NODE_ALLOWANCE
      : SCAN_COMMAND_NODE_ALLOWANCE;
    this.estimatedCommandNodeCount =
      leftCount === 0 ? 1 : rightCount === 0 ? 2 : 5 + indexNodeAllowance;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, inputs, output} = this;
    const hasLookup = inputs.leftTimestamps.length > 0 && inputs.rightTimestamps.length > 0;
    if (!hasLookup) {
      // A zero-length slice can end exactly at its buffer's end. It needs no bindable backing row.
      validateGraphViewsBelongToGraph(id, graph, [
        ...Object.values(inputs),
        ...Object.values(this.getOutputViews())
      ]);
    }
    const active = this.getActivePorts();
    validateGraphChunkBindingRanges(graph, id, {...active.inputs, ...active.outputs});
    if (hasLookup) {
      // The group sort's radix histogram fits within its packed key byte length.
      const scratchByteLength = Math.max(
        inputs.leftTimestamps.length * Uint32Array.BYTES_PER_ELEMENT,
        inputs.rightTimestamps.length * inputs.rightTimestamps.rowByteLength
      );
      validateGPUStorageBindingByteLength(
        graph.device,
        id,
        'join scratch',
        scratchByteLength,
        'reduce left or right timestamp rows'
      );
      validateMaximumCount(
        id,
        'join scratch byteLength',
        scratchByteLength,
        graph.device.limits.maxBufferSize
      );
    }
    return getAsOfJoinNodes(graph, id, {...inputs, output});
  }

  private getActivePorts() {
    const {inputs, output} = this;
    if (inputs.leftTimestamps.length === 0) {
      return {inputs: {}, outputs: {'output.status.count': output.status.count}};
    }
    return {
      inputs: inputs.rightTimestamps.length === 0 ? {leftSourceIds: inputs.leftSourceIds} : inputs,
      outputs: this.getOutputViews()
    };
  }

  private getOutputViews() {
    const {rightRows, validity, leftIds, rightIds, status} = this.output;
    return {
      'output.rightRows': rightRows,
      'output.validity': validity,
      'output.leftIds': leftIds,
      'output.rightIds': rightIds,
      'output.status.count': status.count
    };
  }
}
