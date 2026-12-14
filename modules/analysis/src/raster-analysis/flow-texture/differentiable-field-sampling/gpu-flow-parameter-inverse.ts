// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {resolveGPUSpatialContext} from '../../../analysis-core/contracts/spatial-context';
import type {
  GPUInvalidStatusPort,
  GPUIterationStatusPort,
  GPUUncertaintyStatusPort
} from '../../../analysis-core/contracts/status';
import {validateRequirement} from '../../../analysis-core/kernels/analysis-validation-error';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateSinglePackedView,
  validateViewLength
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../../analysis-core/kernels/graph-chunk-dispatch';
import {
  FLOW_PARAMETER_INVERSE_ID,
  GPU_FLOW_PARAMETER_INVERSE_PARAMETER_LENGTH
} from './field-sampling-parameters';
import {
  getFlowSamplingInputViews,
  type FlowSamplingInput,
  validateFlowSamplingInput
} from './field-sampling-views';
import {
  FLOW_PARAMETER_INVERSE_OPERATION,
  getFlowParameterInverseNodes
} from './flow-parameter-inverse-nodes';

/** At most 64 contributions per lane in each shared deterministic segment. */
const MAXIMUM_OBSERVATION_COUNT = 16_384;
/** Bounds the unrolled graph. */
const MAXIMUM_ITERATIONS = 128;
export const FLOW_INVERSE_STATUS_FIELDS = [
  'iterationCount',
  'converged',
  'iterationLimitReached',
  'invalidCount',
  'unresolvedCount'
] as const;

export type GPUFlowParameterInverseStatus = Required<
  GPUIterationStatusPort & GPUInvalidStatusPort & Pick<GPUUncertaintyStatusPort, 'unresolvedCount'>
>;

export type GPUFlowParameterInverseOutput = {
  /** Accepted lag, one scalar. */
  fittedParameter: GraphDataView<'float32'>;
  /** One-sided objective derivative in increasing lag on the selected side, one scalar. */
  gradient: GraphDataView<'float32'>;
  /** Root mean squared vector error at the accepted lag, one scalar. */
  residual: GraphDataView<'float32'>;
  /** Mean squared lag derivative on the same side as gradient, one scalar. */
  sensitivity: GraphDataView<'float32'>;
  /** Initial loss and accepted loss after each attempted update. Unused slots are NaN. */
  lossHistory: GraphDataView<'float32'>;
  /** One row. Zero means no usable initial fit; all final float scalars are then NaN. */
  validity: GraphDataView<'uint32'>;
  /**
   * iterationCount counts attempted updates, including backtracking rejections. invalidCount
   * counts unusable unmasked rows at the initial lag, or zero when parameter words are invalid.
   * unresolvedCount is one when local rank is zero or unavailable, zero for valid local rank one.
   */
  status: GPUFlowParameterInverseStatus;
};

export type GPUFlowParameterInverseProps = FlowSamplingInput & {
  /** Planar displacements per unit lag, one (x, y) pair per base position. */
  directions: GraphDataView<'float32x2'>;
  /** Observed velocities, one (u, v) pair per base position. */
  observedVelocities: GraphDataView<'float32x2'>;
  /** Nonzero keeps the observation. Omit to use every observation. */
  mask?: GraphDataView<'uint32'>;
  /** Trial attempts after evaluating the initial lag. Defaults to 32. Zero evaluates only. */
  maximumIterations?: number;
  /** Use getGPUFlowParameterInverseParameterValues to write the parameters view. */
  output: GPUFlowParameterInverseOutput;
};

function getOutputViews(output: GPUFlowParameterInverseOutput) {
  return {
    'output.fittedParameter': output.fittedParameter,
    'output.gradient': output.gradient,
    'output.residual': output.residual,
    'output.sensitivity': output.sensitivity,
    'output.lossHistory': output.lossHistory,
    'output.validity': output.validity,
    ...Object.fromEntries(
      FLOW_INVERSE_STATUS_FIELDS.map(name => [`output.status.${name}`, output.status[name]])
    )
  };
}

/**
 * Fits one scalar advection lag to vector observations. Prediction at lag p is the bilinear
 * velocity at position + p * direction, using the same sampler/Jacobian as
 * GPUDifferentiableFieldSampling. At a knot it differentiates the patches entered on each
 * feasible lag side. A projected Gauss–Newton trial follows a ranked descent side and
 * backtracking halves the step after a rejection. Acceptance uses summed squared-error changes.
 *
 * Every unmasked row must be usable at the initial lag. A trial losing any row is rejected.
 * Direction and velocity components must be finite with magnitude at most 1e12. Each nonzero
 * row residual must have at least one component of magnitude 2^-50 or larger. A side is
 * available only when every retained row has finite lag derivatives within the same 1e12 cap.
 * The loss is half the mean squared vector error. The gradient and sensitivity describe the
 * selected descent side, or the most sensitive available side if there is no ranked descent.
 * They are zero when neither side is available. Convergence requires the RMSE tolerance or
 * stationarity on every feasible side with local rank one. A fit can also stop without
 * convergence for lack of a usable descent direction or trial budget. Local sensitivity
 * describes the accepted iterate and does not establish global uniqueness.
 *
 * Compile-time: field dimensions, observation count, view layouts, presence of fieldValidity and
 * mask, spatialContext and maximumIterations. Per-frame: all input view contents. Every submission
 * starts from the supplied initial lag and overwrites the entire loss history and all status words.
 */
export class GPUFlowParameterInverse implements GPUCommandNodeProducer {
  readonly id: string;
  readonly props: Readonly<GPUFlowParameterInverseProps>;
  readonly maximumIterations: number;
  readonly estimatedCommandNodeCount: number;

  constructor(inputProps: GPUFlowParameterInverseProps) {
    const snapshot = captureConstructionFields(inputProps, [
      'id',
      'velocities',
      'fieldValidity',
      'fieldWidth',
      'fieldHeight',
      'positions',
      'directions',
      'observedVelocities',
      'mask',
      'spatialContext',
      'parameters',
      'maximumIterations',
      'output'
    ]);
    const id = snapshot.id ?? FLOW_PARAMETER_INVERSE_ID;
    const identity = {id, contributor: FLOW_PARAMETER_INVERSE_OPERATION};
    const maximumIterations = snapshot.maximumIterations ?? 32;
    validateCapacity(id, 'maximumIterations', maximumIterations, 0, MAXIMUM_ITERATIONS);
    validateFlowSamplingInput(
      id,
      snapshot,
      MAXIMUM_OBSERVATION_COUNT,
      GPU_FLOW_PARAMETER_INVERSE_PARAMETER_LENGTH
    );
    const spatialContext = resolveGPUSpatialContext(id, snapshot.spatialContext, {
      coordinateSpaces: ['planar'],
      metrics: ['native']
    });
    validateRequirement(
      id,
      snapshot.output !== null &&
        typeof snapshot.output === 'object' &&
        !Array.isArray(snapshot.output),
      'output must be a map of caller-owned graph views'
    );
    const capturedOutput = captureConstructionFields(snapshot.output, [
      'fittedParameter',
      'gradient',
      'residual',
      'sensitivity',
      'lossHistory',
      'validity',
      'status'
    ]);
    validateRequirement(
      id,
      capturedOutput.status !== null &&
        typeof capturedOutput.status === 'object' &&
        !Array.isArray(capturedOutput.status),
      'output.status must be a map of named scalar views'
    );
    const status = captureWritableStatusFields(
      id,
      capturedOutput.status,
      FLOW_INVERSE_STATUS_FIELDS
    );
    const output = Object.freeze({...capturedOutput, status});
    const {positions, directions, observedVelocities, mask} = snapshot;
    for (const [name, view] of Object.entries({directions, observedVelocities})) {
      validateSinglePackedView(view, ['float32x2'], identity, name);
      validateViewLength(id, name, view, positions.length);
    }
    if (mask !== undefined) {
      validateSinglePackedView(mask, ['uint32'], identity, 'mask');
      validateViewLength(id, 'mask', mask, positions.length);
    }
    for (const name of [
      'fittedParameter',
      'gradient',
      'residual',
      'sensitivity',
      'lossHistory'
    ] as const) {
      const path = `output.${name}`;
      validateSinglePackedView(output[name], ['float32'], identity, path);
      validateViewLength(
        id,
        path,
        output[name],
        name === 'lossHistory' ? maximumIterations + 1 : 1
      );
    }
    validateSinglePackedView(output.validity, ['uint32'], identity, 'output.validity');
    validateViewLength(id, 'output.validity', output.validity, 1);
    for (const name of FLOW_INVERSE_STATUS_FIELDS) {
      const path = `output.status.${name}`;
      validateSinglePackedView(status[name], ['uint32'], identity, path);
      validateViewLength(id, path, status[name], 1);
    }
    const outputViews = getOutputViews(output);
    validateDisjointWritableViews(id, outputViews, {strictAlignedBindings: true});
    validateGraphOutputsDisjointFromInputs(id, outputViews, {
      ...getFlowSamplingInputViews(snapshot),
      directions,
      observedVelocities,
      mask
    });

    this.id = id;
    this.props = Object.freeze({...snapshot, spatialContext, output});
    this.maximumIterations = maximumIterations;
    // Five initialization nodes, four nodes per evaluation, and two publication nodes.
    this.estimatedCommandNodeCount = 5 + 4 * (maximumIterations + 1) + 2;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props} = this;
    validateGraphChunkBindingRanges(graph, id, {
      ...getFlowSamplingInputViews(props),
      directions: props.directions,
      observedVelocities: props.observedVelocities,
      mask: props.mask,
      ...getOutputViews(props.output)
    });
    return getFlowParameterInverseNodes(graph, this);
  }
}
