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
import {captureConstructionFields} from '../../../analysis-core/kernels/construction-snapshot';
import {
  validateGraphOutputsDisjointFromInputs,
  validateSinglePackedView,
  validateViewLength
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../../analysis-core/kernels/graph-chunk-dispatch';
import {
  createWGSLKernelNode,
  getAutomaticWGSLKernelWorkgroupSize,
  getWGSLKernelBinding as bindView
} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  DIFFERENTIABLE_FIELD_SAMPLING_ID,
  GPU_DIFFERENTIABLE_FIELD_SAMPLING_PARAMETER_LENGTH
} from './field-sampling-parameters';
import {
  getFlowSamplingInputViews,
  type FlowSamplingInput,
  validateFlowSamplingInput
} from './field-sampling-views';
import {validateRequirement} from '../../../analysis-core/kernels/analysis-validation-error';
import {
  FIELD_POSITION_JACOBIAN_WGSL,
  getDifferentiableFieldSamplingWGSL
} from './field-sampling-wgsl';

/** Bounds the number of position and derivative rows written by one stage. */
const MAXIMUM_SAMPLE_COUNT = 1_048_576;
const OPERATION = 'GPUDifferentiableFieldSampling';

export type GPUDifferentiableFieldSamplingOutput = {
  /** Interpolated (u, v), one row per position. */
  velocities: GraphDataView<'float32x2'>;
  /** Position Jacobian columns packed as (du/dx, dv/dx, du/dy, dv/dy). */
  jacobians: GraphDataView<'float32x4'>;
  /** 1 for a finite sample and Jacobian, 0 otherwise. Invalid rows publish NaN in both outputs. */
  validity: GraphDataView<'uint32'>;
};

export type GPUDifferentiableFieldSamplingProps = FlowSamplingInput & {
  /** Caller-owned outputs in position order. Write parameters with the sampling parameter packer. */
  output: GPUDifferentiableFieldSamplingOutput;
};

function getOutputViews(output: GPUDifferentiableFieldSamplingOutput) {
  return {
    'output.velocities': output.velocities,
    'output.jacobians': output.jacobians,
    'output.validity': output.validity
  };
}

/**
 * Samples the streamlines/LIC collocated vector field with its existing cell-centre interpolation
 * and returns the derivative in planar position units. The outer raster is half open along each
 * index axis. Each half-cell edge strip is constant along its clamped axis. At a centre knot the
 * derivative is taken on the increasing-index side, which is constant at the final centre.
 * All four footprint cells must be finite, have component magnitudes at most 2^126, and pass
 * fieldValidity when supplied. Nonfinite derivative arithmetic also yields an invalid row.
 *
 * Compile-time: field dimensions, position count, view layouts, presence of fieldValidity and
 * spatialContext. Per-frame: contents of the positions, velocity, validity and parameter views.
 */
export class GPUDifferentiableFieldSampling implements GPUCommandNodeProducer {
  readonly id: string;
  readonly props: Readonly<GPUDifferentiableFieldSamplingProps>;

  constructor(inputProps: GPUDifferentiableFieldSamplingProps) {
    const snapshot = captureConstructionFields(inputProps, [
      'id',
      'velocities',
      'fieldValidity',
      'fieldWidth',
      'fieldHeight',
      'positions',
      'spatialContext',
      'parameters',
      'output'
    ]);
    const id = snapshot.id ?? DIFFERENTIABLE_FIELD_SAMPLING_ID;
    const identity = {id, contributor: OPERATION};
    validateRequirement(
      id,
      snapshot.output !== null &&
        typeof snapshot.output === 'object' &&
        !Array.isArray(snapshot.output),
      'output must be a map of caller-owned graph views'
    );
    const output = captureConstructionFields(snapshot.output, [
      'velocities',
      'jacobians',
      'validity'
    ]);
    const spatialContext = resolveGPUSpatialContext(id, snapshot.spatialContext, {
      coordinateSpaces: ['planar'],
      metrics: ['native']
    });
    validateFlowSamplingInput(
      id,
      snapshot,
      MAXIMUM_SAMPLE_COUNT,
      GPU_DIFFERENTIABLE_FIELD_SAMPLING_PARAMETER_LENGTH
    );
    validateSinglePackedView(output.velocities, ['float32x2'], identity, 'output.velocities');
    validateSinglePackedView(output.jacobians, ['float32x4'], identity, 'output.jacobians');
    validateSinglePackedView(output.validity, ['uint32'], identity, 'output.validity');
    const outputViews = getOutputViews(output);
    for (const [name, view] of Object.entries(outputViews)) {
      validateViewLength(id, name, view, snapshot.positions.length);
    }
    validateDisjointWritableViews(id, outputViews, {strictAlignedBindings: true});
    validateGraphOutputsDisjointFromInputs(id, outputViews, getFlowSamplingInputViews(snapshot));
    this.id = id;
    this.props = Object.freeze({...snapshot, spatialContext, output});
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props} = this;
    const {positions, velocities, fieldValidity, parameters, fieldWidth, fieldHeight, output} =
      props;
    validateGraphChunkBindingRanges(graph, id, {
      ...getFlowSamplingInputViews(props),
      ...getOutputViews(output)
    });
    return [
      createWGSLKernelNode(graph, {
        id: `${id}-sample`,
        operation: OPERATION,
        invocationCount: positions.length,
        workgroupSize: getAutomaticWGSLKernelWorkgroupSize(positions.length),
        bindings: [
          bindView('positions', positions),
          bindView('velocities', velocities),
          bindView('parameters', parameters),
          ...(fieldValidity ? [bindView('fieldValidity', fieldValidity)] : []),
          bindView('velocityOutput', output.velocities, 'read_write'),
          bindView('jacobianOutput', output.jacobians, 'read_write'),
          bindView('validityOutput', output.validity, 'read_write')
        ],
        declarations:
          getDifferentiableFieldSamplingWGSL(fieldWidth, fieldHeight, !!fieldValidity) +
          FIELD_POSITION_JACOBIAN_WGSL,
        body: /* wgsl */ `
  let extent = getFieldExtent();
  let positionWord = positionsOffset + 2u * index;
  let position = vec2f(positions[positionWord], positions[positionWord + 1u]);
  var result = invalidFieldSample();
  if (isValidFieldExtent(extent) && isFinitePair(position)) {
    result = sampleFieldWithJacobian(position, extent);
  }
  let velocityWord = velocityOutputOffset + 2u * index;
  let jacobianWord = jacobianOutputOffset + 4u * index;
  velocityOutput[velocityWord] = result.velocity.x;
  velocityOutput[velocityWord + 1u] = result.velocity.y;
  jacobianOutput[jacobianWord] = result.derivativeX.x;
  jacobianOutput[jacobianWord + 1u] = result.derivativeX.y;
  jacobianOutput[jacobianWord + 2u] = result.derivativeY.x;
  jacobianOutput[jacobianWord + 3u] = result.derivativeY.y;
  validityOutput[validityOutputOffset + index] = result.validity;`
      })
    ];
  }
}
