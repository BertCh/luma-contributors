// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPUSpatialContext} from '../../../analysis-core/contracts/spatial-context';
import {captureConstructionFields} from '../../../analysis-core/kernels/construction-snapshot';
import {
  validateCommandNodeBudget,
  validateRequirement
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {GPU_SPLAT_TRAINING_WEIGHT_LENGTH} from '../splat-training-parameters';
import {
  PROJECT_TRAINING_GAUSSIAN_BODY,
  SPLAT_TRAINING_PROJECTION_WGSL
} from './splat-training-projection-kernels';
import {
  captureProjectionStatus,
  createProjectionPublicationNodes,
  preflightProjection,
  PROJECTION_INVALID_REDUCTION_NODES,
  validateProjectionBindings,
  validateProjectionView,
  validateSplatTrainingProjectionInput
} from './splat-training-projection-nodes';
import {
  SPLAT_TRAINING_PROJECTION_ID,
  type GPUSplatTrainingProjectionStatus,
  type SplatTrainingProjectionInput
} from './splat-training-projection-parameters';

const PROJECTION_OPERATION = 'GPUSplatTrainingProjection';

export type GPUSplatTrainingProjectionOutput = {
  /** Camera z per splat. Direct input to GPUSplatTrainingStep.depths. */
  depths: GraphDataView<'float32'>;
  /** Projected weights in the exact layout of GPUSplatTrainingStep.output.optimizer.weights. */
  weights: GraphDataView<'float32'>;
  /** 1 for an encodable row. A rejected row is 0 and writes NaN to its depth and all weights. */
  validity: GraphDataView<'uint32'>;
  /** complete certifies all rows, invalidCount counts rejected splats, approximation is always 1. */
  status: GPUSplatTrainingProjectionStatus;
};

export type GPUSplatTrainingProjectionProps = SplatTrainingProjectionInput & {
  /** One packed [linear red, green, blue, opacityLogit] per splat. Passed through unchanged. */
  appearance: GraphDataView<'float32x4'>;
  output: GPUSplatTrainingProjectionOutput;
};

/**
 * Projects at most 256 local Cartesian Gaussians into the unchanged projected training step.
 * Uses the pinhole mean and the first-order covariance pushforward J R C Rᵀ Jᵀ, without a
 * low-pass term. Camera axes are x right, y down, z forward. Depth must lie strictly inside
 * (near, far) and exceed 1/256 scene units. Rejected rows remain in place and cause incomplete
 * training if passed through. Keep world positions/translation within ±65536, covariance words
 * within ±1048576, focal lengths in (0, 4096], and principal points within ±16384 pixels.
 * The encoded weights must meet the projected trainer's appearance, mean and Cholesky limits.
 *
 * Compile-time: view identities, formats, lengths and spatialContext.
 * Per-frame: positions, covariances, camera and appearance contents.
 */
export class GPUSplatTrainingProjection implements GPUCommandNodeProducer {
  readonly id: string;
  readonly output: GPUSplatTrainingProjectionOutput;
  readonly spatialContext: GPUSpatialContext;
  readonly estimatedCommandNodeCount = 2 + PROJECTION_INVALID_REDUCTION_NODES;

  private readonly props: Readonly<
    Pick<GPUSplatTrainingProjectionProps, 'positions' | 'covariances' | 'camera' | 'appearance'>
  >;
  private readonly bindings: Record<string, GraphDataView | undefined>;
  private readonly splatCount: number;

  constructor(input: GPUSplatTrainingProjectionProps) {
    const props = captureConstructionFields(input, [
      'id',
      'positions',
      'covariances',
      'camera',
      'spatialContext',
      'appearance',
      'output'
    ]);
    const id = props.id ?? SPLAT_TRAINING_PROJECTION_ID;
    this.id = id;
    const {splatCount, spatialContext} = validateSplatTrainingProjectionInput(id, props);
    const {positions, covariances, camera, appearance} = props;
    validateProjectionView(id, 'appearance', appearance, 'float32x4', splatCount);
    validateRequirement(id, props.output != null, 'output must be given');
    const captured = captureConstructionFields(props.output, [
      'depths',
      'weights',
      'validity',
      'status'
    ]);
    const {depths, weights, validity} = captured;
    const status = captureProjectionStatus(id, captured.status);
    validateProjectionView(id, 'output.depths', depths, 'float32', splatCount);
    validateProjectionView(
      id,
      'output.weights',
      weights,
      'float32',
      splatCount * GPU_SPLAT_TRAINING_WEIGHT_LENGTH
    );
    validateProjectionView(id, 'output.validity', validity, 'uint32', splatCount);
    this.bindings = validateProjectionBindings(
      id,
      {positions, covariances, camera, appearance},
      {'output.depths': depths, 'output.weights': weights, 'output.validity': validity},
      status
    );
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    this.props = props;
    this.output = Object.freeze({...captured, status});
    this.splatCount = splatCount;
    this.spatialContext = spatialContext;
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props, output, splatCount} = this;
    preflightProjection(graph, id, this.bindings, 8, splatCount, false);
    const invalidRows = createTransientView(graph, `${id}-invalid-rows`, 'uint32', splatCount);
    const binding = getWGSLKernelBinding;
    return [
      createWGSLKernelNode(graph, {
        id: `${id}-project`,
        operation: PROJECTION_OPERATION,
        variant: 'perspective',
        invocationCount: splatCount,
        bindings: [
          binding('positions', props.positions),
          binding('covariances', props.covariances),
          binding('camera', props.camera),
          binding('appearance', props.appearance),
          binding('weights', output.weights, 'read_write'),
          binding('depths', output.depths, 'read_write'),
          binding('validity', output.validity, 'read_write'),
          binding('invalidRows', invalidRows, 'read_write')
        ],
        declarations: SPLAT_TRAINING_PROJECTION_WGSL,
        body: PROJECT_TRAINING_GAUSSIAN_BODY
      }),
      ...createProjectionPublicationNodes(
        graph,
        id,
        PROJECTION_OPERATION,
        invalidRows,
        output.status
      )
    ];
  }
}
