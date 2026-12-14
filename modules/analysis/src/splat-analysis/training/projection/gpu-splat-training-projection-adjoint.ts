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
  SPLAT_TRAINING_CAMERA_SUM_WGSL,
  SUM_SPLAT_TRAINING_CAMERA_BODY
} from './splat-training-camera-sum-wgsl';
import {
  getSplatTrainingProjectionAdjointBody,
  SPLAT_TRAINING_PROJECTION_ADJOINT_WGSL
} from './splat-training-projection-kernels';
import {
  captureProjectionStatus,
  preflightProjection,
  validateProjectionBindings,
  validateProjectionView,
  validateSplatTrainingProjectionInput
} from './splat-training-projection-nodes';
import {
  GPU_SPLAT_TRAINING_PROJECTION_CAMERA_GRADIENT_LENGTH,
  GPU_SPLAT_TRAINING_PROJECTION_GRADIENT_LENGTH,
  SPLAT_TRAINING_PROJECTION_ADJOINT_ID,
  type GPUSplatTrainingProjectionStatus,
  type SplatTrainingProjectionInput
} from './splat-training-projection-parameters';

const PROJECTION_ADJOINT_OPERATION = 'GPUSplatTrainingProjectionAdjoint';
const CAMERA_WORDS = GPU_SPLAT_TRAINING_PROJECTION_CAMERA_GRADIENT_LENGTH;

export type GPUSplatTrainingProjectionAdjointOutput = {
  /** Per splat: world mean xyz, then world covariance [xx, xy, xz, yy, yz, zz]. */
  gradients: GraphDataView<'float32'>;
  /**
   * Sum over splats as [rotationX, rotationY, rotationZ, translationX, translationY, translationZ,
   * focalLengthX, focalLengthY, principalPointX, principalPointY]. The rotation perturbation left
   * multiplies the world-to-camera rotation by exp([delta]×), with translation held fixed.
   * Translation increments are additive in camera coordinates. Focals and principal are in pixels.
   * All ten entries are NaN when any row fails.
   */
  cameraGradients: GraphDataView<'float32'>;
  /** complete certifies the entire adjoint, invalidCount counts rejected rows, approximation is 1. */
  status: GPUSplatTrainingProjectionStatus;
};

export type GPUSplatTrainingProjectionAdjointProps = SplatTrainingProjectionInput & {
  /** Per-row validity from GPUSplatTrainingProjection.output.validity for the same forward pass. */
  projectionValidity: GraphDataView<'uint32'>;
  /**
   * GPUSplatTrainingStep.output.gradients (physical, not optimizerGradients), or the same
   * nine-word layout from another loss. Only words 4–8 are read: pixel mean x/y and covariance
   * xx/xy/yy. An incomplete training step already supplies NaNs to these words.
   */
  projectedGradients: GraphDataView<'float32'>;
  /** Optional direct loss gradient of each projected depth, in source order. Defaults to zero. */
  depthAdjoints?: GraphDataView<'float32'>;
  output: GPUSplatTrainingProjectionAdjointOutput;
};

/**
 * Applies the transpose of the 3D-to-screen projection differential to physical image adjoints.
 * The primal views must still contain the scene and camera used by the forward projection.
 * Differentiates the first-order screen covariance, including its dependence on centre depth,
 * camera rotation and focal length. Each packed covariance cross term represents both symmetric
 * matrix entries. Validity, support membership, sorting and clip-plane settings are held fixed.
 * A rejected row writes NaN to its scene gradients. Valid rows retain their individual gradients
 * while the shared camera sum is withheld. Per-row camera terms must be within ±2^118 so their
 * exact integer sum rounds to a finite float32. A row is also rejected when a conservative
 * geometry-dependent bound on the pullback intermediates exceeds 2^126.
 *
 * Compile-time: view identities, formats and lengths, depthAdjoints presence and spatialContext.
 * Per-frame: positions, covariances, camera, projectionValidity, projectedGradients and optional
 * depthAdjoints contents.
 */
export class GPUSplatTrainingProjectionAdjoint implements GPUCommandNodeProducer {
  readonly id: string;
  readonly output: GPUSplatTrainingProjectionAdjointOutput;
  readonly spatialContext: GPUSpatialContext;
  readonly estimatedCommandNodeCount = 2;

  private readonly props: Readonly<
    Pick<
      GPUSplatTrainingProjectionAdjointProps,
      | 'positions'
      | 'covariances'
      | 'camera'
      | 'projectionValidity'
      | 'projectedGradients'
      | 'depthAdjoints'
    >
  >;
  private readonly bindings: Record<string, GraphDataView | undefined>;
  private readonly splatCount: number;

  constructor(input: GPUSplatTrainingProjectionAdjointProps) {
    const props = captureConstructionFields(input, [
      'id',
      'positions',
      'covariances',
      'camera',
      'spatialContext',
      'projectionValidity',
      'projectedGradients',
      'depthAdjoints',
      'output'
    ]);
    const id = props.id ?? SPLAT_TRAINING_PROJECTION_ADJOINT_ID;
    this.id = id;
    const {splatCount, spatialContext} = validateSplatTrainingProjectionInput(id, props);
    const {positions, covariances, camera, projectionValidity, projectedGradients, depthAdjoints} =
      props;
    validateProjectionView(id, 'projectionValidity', projectionValidity, 'uint32', splatCount);
    validateProjectionView(
      id,
      'projectedGradients',
      projectedGradients,
      'float32',
      splatCount * GPU_SPLAT_TRAINING_WEIGHT_LENGTH
    );
    if (depthAdjoints !== undefined) {
      validateProjectionView(id, 'depthAdjoints', depthAdjoints, 'float32', splatCount);
    }
    validateRequirement(id, props.output != null, 'output must be given');
    const captured = captureConstructionFields(props.output, [
      'gradients',
      'cameraGradients',
      'status'
    ]);
    const {gradients, cameraGradients} = captured;
    const status = captureProjectionStatus(id, captured.status);
    validateProjectionView(
      id,
      'output.gradients',
      gradients,
      'float32',
      splatCount * GPU_SPLAT_TRAINING_PROJECTION_GRADIENT_LENGTH
    );
    validateProjectionView(id, 'output.cameraGradients', cameraGradients, 'float32', CAMERA_WORDS);
    this.bindings = validateProjectionBindings(
      id,
      {positions, covariances, camera, projectionValidity, projectedGradients, depthAdjoints},
      {'output.gradients': gradients},
      status,
      {'output.cameraGradients': cameraGradients}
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
    preflightProjection(graph, id, this.bindings, props.depthAdjoints ? 8 : 7, splatCount, true);
    const cameraPartials = createTransientView(
      graph,
      `${id}-camera-rows`,
      'float32',
      splatCount * (CAMERA_WORDS + 1)
    );
    const binding = getWGSLKernelBinding;
    return [
      createWGSLKernelNode(graph, {
        id: `${id}-differentiate`,
        operation: PROJECTION_ADJOINT_OPERATION,
        variant: 'perspective-adjoint',
        invocationCount: splatCount,
        bindings: [
          binding('positions', props.positions),
          binding('covariances', props.covariances),
          binding('camera', props.camera),
          binding('projectionValidity', props.projectionValidity),
          binding('projectedGradients', props.projectedGradients),
          ...(props.depthAdjoints ? [binding('depthAdjoints', props.depthAdjoints)] : []),
          binding('gradients', output.gradients, 'read_write'),
          binding('cameraPartials', cameraPartials, 'read_write')
        ],
        declarations: SPLAT_TRAINING_PROJECTION_ADJOINT_WGSL,
        body: getSplatTrainingProjectionAdjointBody(Boolean(props.depthAdjoints))
      }),
      createWGSLKernelNode(graph, {
        id: `${id}-publish`,
        operation: PROJECTION_ADJOINT_OPERATION,
        variant: 'camera-sum',
        invocationCount: CAMERA_WORDS,
        constants: {SPLAT_COUNT: splatCount},
        bindings: [
          binding('cameraPartials', cameraPartials),
          binding('cameraGradients', output.cameraGradients, 'read_write'),
          binding('complete', output.status.complete, 'read_write'),
          binding('publishedInvalidCount', output.status.invalidCount, 'read_write'),
          binding('approximation', output.status.approximation, 'read_write')
        ],
        declarations: SPLAT_TRAINING_CAMERA_SUM_WGSL,
        body: SUM_SPLAT_TRAINING_CAMERA_BODY
      })
    ];
  }
}
