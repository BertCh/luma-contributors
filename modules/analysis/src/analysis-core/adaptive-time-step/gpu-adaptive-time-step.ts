// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPUApproximationStatusPort, GPUIterationStatusPort} from '../contracts/status';
import {getGraphViewPhysicalBufferIdentity} from '../graph-support/buffer-identity';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../kernels/construction-snapshot';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../kernels/gpu-contributor-utils';
import {validateGraphChunkBindingRanges} from '../kernels/graph-chunk-dispatch';
import {getAdaptiveTimeStepNodes, getTimeStepReductionShapes} from './adaptive-time-step-nodes';
import {
  ADAPTIVE_TIME_STEP_STATUS_FIELDS,
  GPU_ADAPTIVE_TIME_STEP_MAXIMUM_CELL_COUNT,
  GPU_ADAPTIVE_TIME_STEP_MAXIMUM_ITERATION_COUNT,
  GPU_ADAPTIVE_TIME_STEP_MAXIMUM_RETRY_COUNT,
  GPU_ADAPTIVE_TIME_STEP_MAXIMUM_STEP_COUNT,
  GPU_ADAPTIVE_TIME_STEP_PARAMETER_LENGTH
} from './adaptive-time-step-parameters';

/** All fields are one-row uint32 views, rewritten on each encoding. */
export type GPUAdaptiveTimeStepStatus = Required<
  GPUIterationStatusPort & GPUApproximationStatusPort
> & {
  /** Accepted physical steps in this encoding. */
  stepCount: GraphDataView<'uint32'>;
  /** Rejected trials in this encoding, including a terminal rejection. */
  rejectionCount: GraphDataView<'uint32'>;
  /** One when an error-test rejection exhausted the permitted retries for its physical step. */
  retryLimitReached: GraphDataView<'uint32'>;
  /** One for usable input, normal durations and normal half-Courant numbers at nonzero rate. */
  validity: GraphDataView<'uint32'>;
};

export type GPUAdaptiveTimeStepOutput = {
  /** Last accepted field, or the original field if no step was accepted. */
  values: GraphDataView<'float32'>;
  /** One duration in seconds per accepted step, in acceptance order, with the unused tail zeroed. */
  acceptedTimeSteps: GraphDataView<'float32'>;
  status: GPUAdaptiveTimeStepStatus;
};

export type GPUAdaptiveTimeStepProps = {
  id?: string;
  /** Packed float32 field on a uniform periodic line. Length defines the number of cells. */
  initialValues: GraphDataView<'float32'>;
  /** Packed float32 controls from getGPUAdaptiveTimeStepParameterValues. */
  parameters: GraphDataView<'float32'>;
  /** Requested number of accepted steps per encoding. */
  maximumSteps: number;
  /** Number of scheduled trial slots per encoding, including rejected attempts. Zero is allowed. */
  maximumIterations: number;
  /** Number of retries after the first rejection of each physical step. Defaults to eight. */
  maximumRetries?: number;
  output: GPUAdaptiveTimeStepOutput;
};

/**
 * Advances a periodic one-dimensional scalar field with GPU-resident adaptive timestep control.
 * The CFL cap and maximum embedded error control a conservative first-order upwind stencil.
 * Each attempt snapshots the last accepted field. A rejection restores the snapshot and halves
 * the duration within this encoding. An acceptance commits two half steps and allows doubling.
 * The absolute tolerance applies locally to one trial.
 *
 * Per-frame: the contents of initialValues and parameters. Each encoding starts from initialValues.
 * Compile-time: ID, view bindings and lengths, maximumSteps, maximumIterations and maximumRetries.
 * Use distinct physical buffers for all ports, including encode-time replacements.
 * `converged` certifies that all requested steps were accepted. `iterationLimitReached` marks
 * exhaustion before convergence, including a simultaneous retry-limit exit. A nonzero-rate
 * trial with a half-Courant number below the smallest positive normal float32 terminates with
 * `validity = 0`. `approximation`
 * is one for this numerical scheme. Every exit publishes the accepted prefix and its history.
 */
export class GPUAdaptiveTimeStep implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly props: GPUAdaptiveTimeStepProps & {maximumRetries: number};
  private readonly views: Readonly<Record<string, GraphDataView>>;
  private readonly reductionShapes: ReturnType<typeof getTimeStepReductionShapes>;

  constructor(props: GPUAdaptiveTimeStepProps) {
    const captured = captureConstructionFields(props, [
      'id',
      'initialValues',
      'parameters',
      'maximumSteps',
      'maximumIterations',
      'maximumRetries',
      'output'
    ]);
    const id = captured.id ?? 'adaptive-time-step';
    this.id = id;
    const {initialValues, parameters, maximumSteps, maximumIterations} = captured;
    const maximumRetries = captured.maximumRetries ?? GPU_ADAPTIVE_TIME_STEP_MAXIMUM_RETRY_COUNT;
    validateCapacity(
      id,
      'maximumSteps',
      maximumSteps,
      1,
      GPU_ADAPTIVE_TIME_STEP_MAXIMUM_STEP_COUNT
    );
    validateCapacity(
      id,
      'maximumIterations',
      maximumIterations,
      0,
      GPU_ADAPTIVE_TIME_STEP_MAXIMUM_ITERATION_COUNT
    );
    validateCapacity(
      id,
      'maximumRetries',
      maximumRetries,
      0,
      GPU_ADAPTIVE_TIME_STEP_MAXIMUM_RETRY_COUNT
    );
    validateSinglePackedView(initialValues, ['float32'], `${id} initialValues`, id);
    const cellCount = initialValues.length;
    validateCapacity(
      id,
      'initialValues.length',
      cellCount,
      1,
      GPU_ADAPTIVE_TIME_STEP_MAXIMUM_CELL_COUNT
    );
    validateRequirement(
      id,
      captured.output !== null && typeof captured.output === 'object',
      'output must supply values, acceptedTimeSteps and status'
    );
    const outputFields = captureConstructionFields(captured.output, [
      'values',
      'acceptedTimeSteps',
      'status'
    ]);
    validateRequirement(
      id,
      outputFields.status !== null && typeof outputFields.status === 'object',
      'output.status must supply the timestep status views'
    );
    const status = captureWritableStatusFields(
      id,
      outputFields.status,
      ADAPTIVE_TIME_STEP_STATUS_FIELDS
    );
    const output = {...outputFields, status};
    const views: Record<string, GraphDataView> = {initialValues};
    const buffers = new Map([[getGraphViewPhysicalBufferIdentity(initialValues), 'initialValues']]);
    for (const [name, view, format, length] of [
      ['parameters', parameters, 'float32', GPU_ADAPTIVE_TIME_STEP_PARAMETER_LENGTH],
      ['output.values', output.values, 'float32', cellCount],
      ['output.acceptedTimeSteps', output.acceptedTimeSteps, 'float32', maximumSteps],
      ...ADAPTIVE_TIME_STEP_STATUS_FIELDS.map(
        field => [`output.status.${field}`, status[field], 'uint32', 1] as const
      )
    ] as const) {
      validateViewLength(id, name, view, length);
      validateSinglePackedView(view, [format], `${id} ${name}`, id);
      const identity = getGraphViewPhysicalBufferIdentity(view);
      const previous = buffers.get(identity);
      validateRequirement(
        id,
        previous === undefined,
        `${name} must use a distinct physical buffer (conflicts with ${previous})`
      );
      buffers.set(identity, name);
      views[name] = view;
    }

    this.props = {...captured, maximumRetries, output};
    this.views = views;
    this.reductionShapes = getTimeStepReductionShapes(cellCount);
    // Initialize field and controls, publish status, and emit four local passes per attempt.
    const reductionNodeCount = this.reductionShapes.length;
    this.estimatedCommandNodeCount =
      3 + reductionNodeCount + maximumIterations * (4 + reductionNodeCount);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    validateGraphChunkBindingRanges(graph, this.id, this.views);
    return getAdaptiveTimeStepNodes(graph, this.id, this.props, this.reductionShapes);
  }
}
