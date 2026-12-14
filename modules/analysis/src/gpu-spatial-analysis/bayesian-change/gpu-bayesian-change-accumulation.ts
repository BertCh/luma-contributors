// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core/api';
import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPUBoundedResultStatusPort} from '../../analysis-core/contracts/status';
import {validateWritableImportHandles} from '../../analysis-core/counter-random-stream/validate-writable-import-handles';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateGPUStorageBindingByteLength,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {createBayesianChangeNodes} from './bayesian-change-nodes';
import {
  BAYESIAN_CHANGE_ID,
  MAXIMUM_BAYESIAN_CHANGE_EPOCH_COUNT,
  MAXIMUM_BAYESIAN_CHANGE_ROW_COUNT
} from './bayesian-change-parameters';

const STATUS_FIELDS = ['invalidCount', 'complete', 'approximation'] as const;
// The posterior dispatch binds eight views whether or not the evidence encoder uses a mask.
const MAXIMUM_NONEMPTY_STORAGE_BINDING_COUNT = 8;
// At the row cap, each of the four segmented scans uses up to three levels and two carries.
const SCAN_COMMAND_ALLOWANCE = 4 * 5;
// The validity sum uses up to three reduction levels, plus a final copy if needed.
const STATUS_REDUCTION_COMMAND_ALLOWANCE = 4;

export type GPUBayesianChangeAccumulationOutput = {
  /**
   * [unchanged, disappearance, modification, any change] per object/epoch. Invalid rows are NaN.
   * The GPU may flush subnormal category weights to zero before summing. Combined change
   * probabilities below approximately 2^-125 can lose mass, even in the normal float32 range.
   */
  posterior: GraphDataView<'float32x4'>;
  /** One when the row has a defined posterior and no malformed likelihood at that epoch. */
  validity: GraphDataView<'uint32'>;
  /**
   * One uint32 row per field. invalidCount counts every row with validity zero.
   * complete is one when all rows are valid (including empty batches). approximation is one
   * on nonempty batches. Log evidence quantization and float32 underflow affect precision.
   */
  status: Required<Pick<GPUBoundedResultStatusPort, (typeof STATUS_FIELDS)[number]>>;
};

export type GPUBayesianChangeAccumulationProps = {
  id?: string;
  /** Number of chronological slots per object, from 0 to 256. No timestamps are read. */
  epochCount: number;
  /**
   * A [unchanged, disappearance, modification] prior per object. Each weight must be finite
   * in [0, 1] and at least one must be positive. The weights are normalized by the contributor.
   */
  priors: GraphDataView<'float32x3'>;
  /**
   * A [P(observation | unchanged), P(observation | disappearance), P(observation | modification)]
   * row of finite values in [0, 1] per slot, in object-major order.
   */
  likelihoods: GraphDataView<'float32x3'>;
  /** Zero skips the observation, including its likelihood validation. Omit to observe every slot. */
  mask?: GraphDataView<'uint32'>;
  /** Caller-owned destinations. Row views have exactly priors.length × epochCount rows. */
  output: GPUBayesianChangeAccumulationOutput;
};

/**
 * Computes every prefix posterior for one fixed hypothesis per object or region. Observations
 * are conditionally independent under each hypothesis. A zero likelihood rules out that
 * hypothesis for the remainder of the series. If all supported hypotheses are ruled out,
 * the epoch and all later epochs for that object have an undefined posterior.
 * A malformed observation invalidates its row and contributes no evidence to later rows.
 *
 * Compile-time: id, epochCount, view shapes and mask presence.
 * Per-frame: all view contents. Replaying with newly observed slots recomputes from the priors.
 */
export class GPUBayesianChangeAccumulation implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly props: Readonly<GPUBayesianChangeAccumulationProps>;
  private readonly inputs: Readonly<Record<string, GraphDataView | undefined>>;
  private readonly outputs: Readonly<Record<string, GraphDataView>>;

  constructor(source: GPUBayesianChangeAccumulationProps) {
    const fields = captureConstructionFields(source, [
      'id',
      'epochCount',
      'priors',
      'likelihoods',
      'mask',
      'output'
    ]);
    const id = fields.id ?? BAYESIAN_CHANGE_ID;
    const identity = {id, contributor: 'GPUBayesianChangeAccumulation'};
    validateCapacity(id, 'epochCount', fields.epochCount, 0, MAXIMUM_BAYESIAN_CHANGE_EPOCH_COUNT);
    validateRequirement(
      id,
      fields.output != null && typeof fields.output === 'object',
      'output must provide posterior, validity and status'
    );
    const outputFields = captureConstructionFields(fields.output, [
      'posterior',
      'validity',
      'status'
    ]);
    validateRequirement(
      id,
      outputFields.status != null && typeof outputFields.status === 'object',
      'output.status must provide invalidCount, complete and approximation views'
    );
    const status = captureWritableStatusFields(identity, outputFields.status, STATUS_FIELDS);
    const output = Object.freeze({...outputFields, status});

    validateSinglePackedView(fields.priors, ['float32x3'], identity, 'priors');
    validateSinglePackedView(fields.likelihoods, ['float32x3'], identity, 'likelihoods');
    const rowCount = fields.priors.length * fields.epochCount;
    validateMaximumCount(
      id,
      'priors.length × epochCount',
      rowCount,
      MAXIMUM_BAYESIAN_CHANGE_ROW_COUNT
    );
    validateViewLength(id, 'likelihoods', fields.likelihoods, rowCount);
    if (fields.mask !== undefined) {
      validateSinglePackedView(fields.mask, ['uint32'], identity, 'mask');
      validateViewLength(id, 'mask', fields.mask, rowCount);
    }
    validateSinglePackedView(output.posterior, ['float32x4'], identity, 'output.posterior');
    validateViewLength(id, 'output.posterior', output.posterior, rowCount);
    validateSinglePackedView(output.validity, ['uint32'], identity, 'output.validity');
    validateViewLength(id, 'output.validity', output.validity, rowCount);

    const inputs = {priors: fields.priors, likelihoods: fields.likelihoods, mask: fields.mask};
    const posteriorOutputs = {
      'output.posterior': output.posterior,
      'output.validity': output.validity
    };
    const statusOutputs: Record<string, GraphDataView> = {};
    for (const field of STATUS_FIELDS) {
      const name = `output.status.${field}`;
      const view = status[field];
      validateSinglePackedView(view, ['uint32'], identity, name);
      validateViewLength(id, name, view, 1);
      statusOutputs[name] = view;
    }
    const outputs = {...posteriorOutputs, ...statusOutputs};
    validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
    validateDisjointWritableViews(id, outputs, {separateDispatches: true});
    if (rowCount > 0) {
      validateDisjointWritableViews(id, posteriorOutputs, {strictAlignedBindings: true});
    }
    validateDisjointWritableViews(id, statusOutputs, {strictAlignedBindings: true});
    validateWritableImportHandles(id, outputs, inputs);
    for (const [name, view] of Object.entries({...inputs, ...outputs})) {
      if (view) {
        validateRequirement(
          id,
          (view.buffer.usage & Buffer.STORAGE) !== 0,
          `${name} buffer usage must include Buffer.STORAGE`
        );
      }
    }
    // The nonempty route adds evidence encoding, posterior publication, and status publication.
    this.estimatedCommandNodeCount =
      rowCount === 0 ? 1 : SCAN_COMMAND_ALLOWANCE + STATUS_REDUCTION_COMMAND_ALLOWANCE + 3;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    this.id = id;
    this.props = Object.freeze({...fields, output});
    this.inputs = Object.freeze(inputs);
    this.outputs = Object.freeze(outputs);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props} = this;
    const rowCount = props.likelihoods.length;
    validateMaximumCount(
      id,
      'storage bindings required per shader stage',
      rowCount === 0 ? STATUS_FIELDS.length : MAXIMUM_NONEMPTY_STORAGE_BINDING_COUNT,
      graph.device.limits.maxStorageBuffersPerShaderStage,
      'device.limits.maxStorageBuffersPerShaderStage'
    );
    validateGraphViewsBelongToGraph(id, graph, [
      ...Object.values(this.inputs),
      ...Object.values(this.outputs)
    ]);
    const {status} = props.output;
    validateGraphChunkBindingRanges(
      graph,
      id,
      rowCount === 0
        ? {
            'output.status.invalidCount': status.invalidCount,
            'output.status.complete': status.complete,
            'output.status.approximation': status.approximation
          }
        : {...this.inputs, ...this.outputs}
    );
    if (rowCount > 0) {
      const scratchByteLength = rowCount * Uint32Array.BYTES_PER_ELEMENT;
      validateGPUStorageBindingByteLength(
        graph.device,
        id,
        'log evidence scratch',
        scratchByteLength,
        'reduce priors.length or epochCount'
      );
      validateMaximumCount(
        id,
        'log evidence scratch byte length',
        scratchByteLength,
        graph.device.limits.maxBufferSize
      );
    }
    return createBayesianChangeNodes(graph, id, props);
  }
}
