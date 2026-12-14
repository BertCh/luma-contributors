// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getViewElementOffset,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {resolveGPUSpatialContext, type GPUSpatialContext} from '../../contracts/spatial-context';
import {getGraphViewPhysicalBufferIdentity} from '../../graph-support/buffer-identity';
import {captureConstructionFields} from '../construction-snapshot';
import {
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../gpu-contributor-utils';
import {createWGSLKernelNode} from '../wgsl-kernel-nodes';
import {
  POSE_LEAST_SQUARES_BODY,
  POSE_LEAST_SQUARES_DECLARATIONS
} from './pose-least-squares-kernels';
import {
  POSE_LEAST_SQUARES_ID,
  POSE_PARAMETER_COUNT,
  POSE_STEP_COMPONENT_COUNT,
  validateGPUPoseLeastSquaresShape,
  type PoseLeastSquaresShape
} from './pose-least-squares-parameters';

export type GPUPoseLeastSquaresOutput = {
  /** Six float32 words per pose: rotation vector (radians), then camera-frame translation. */
  step: GraphDataView<'float32'>;
  /** Per pose: [current objective, trial objective, retained objective, next damping]. */
  diagnostics: GraphDataView<'float32x4'>;
  /** One uint32 word per pose, with bits from POSE_LEAST_SQUARES_FLAGS. */
  flags: GraphDataView<'uint32'>;
};

export type GPUPoseLeastSquaresProps = PoseLeastSquaresShape & {
  id?: string;
  /** Native planar descriptor for the local camera coordinates. Defaults to native units. */
  spatialContext?: GPUSpatialContext;
  /** Batch-major packed [x, y, z] at the current pose, with positive z forward. */
  cameraPositions: GraphDataView<'float32x3'>;
  /** Batch-major packed [u, v] in normalized pinhole image coordinates. */
  observations: GraphDataView<'float32x2'>;
  /** Zero excludes a slot before any reads of its position or observation. */
  mask: GraphDataView<'uint32'>;
  /** One finite nonnegative damping value per pose, clamped to the parameter interval. */
  damping: GraphDataView<'float32'>;
  /** Four floats packed by getGPUPoseLeastSquaresParameterValues; usable with GPUParameterBuffer. */
  parameters: GraphDataView<'float32'>;
  output: GPUPoseLeastSquaresOutput;
};

/**
 * One bounded Gauss–Newton or damped least-squares pose attempt per independent batch row.
 * Reference tier: one invocation walks at most 64 correspondences twice and solves a local
 * six-dimensional system. Prefer CPUPoseLeastSquaresOperation when the data is already on the CPU.
 *
 * Compile-time: id, spatialContext, batchCount, observationCount and view layouts.
 * Per-frame: all input view contents. Every dispatch replaces the full output.
 * One proposal is the fixed budget. Apply an accepted step as
 * `positionNext = Exp(rotationVector) * position + translation`, then relinearize externally.
 * Rejected rows keep the current pose. A missing objective or uncomputed trial is NaN.
 * An observation loss above 2^120 makes the current loss or trial unusable.
 */
export class GPUPoseLeastSquares implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount = 1;
  readonly props: Readonly<
    Omit<GPUPoseLeastSquaresProps, 'output'> & {output: Readonly<GPUPoseLeastSquaresOutput>}
  >;

  constructor(props: GPUPoseLeastSquaresProps) {
    const snapshot = captureConstructionFields(props, [
      'id',
      'spatialContext',
      'batchCount',
      'observationCount',
      'cameraPositions',
      'observations',
      'mask',
      'damping',
      'parameters',
      'output'
    ]);
    const id = snapshot.id ?? POSE_LEAST_SQUARES_ID;
    const spatialContext = resolveGPUSpatialContext(id, snapshot.spatialContext, {
      coordinateSpaces: ['planar'],
      metrics: ['native'],
      measure: 'distance'
    });
    validateGPUPoseLeastSquaresShape(id, snapshot);
    validateRequirement(
      id,
      snapshot.output != null && typeof snapshot.output === 'object',
      'output must supply step, diagnostics and flags views'
    );
    const output = captureConstructionFields(snapshot.output, ['step', 'diagnostics', 'flags']);
    const correspondenceCount = snapshot.batchCount * snapshot.observationCount;
    for (const [name, view, format, length] of [
      ['cameraPositions', snapshot.cameraPositions, 'float32x3', correspondenceCount],
      ['observations', snapshot.observations, 'float32x2', correspondenceCount],
      ['mask', snapshot.mask, 'uint32', correspondenceCount],
      ['damping', snapshot.damping, 'float32', snapshot.batchCount],
      ['parameters', snapshot.parameters, 'float32', POSE_PARAMETER_COUNT],
      ['output.step', output.step, 'float32', snapshot.batchCount * POSE_STEP_COMPONENT_COUNT],
      ['output.diagnostics', output.diagnostics, 'float32x4', snapshot.batchCount],
      ['output.flags', output.flags, 'uint32', snapshot.batchCount]
    ] as const) {
      validateSinglePackedView(view, [format], {id, contributor: 'GPUPoseLeastSquares'}, name);
      validateViewLength(id, name, view, length);
    }
    const outputs = Object.values(output);
    validateRequirement(
      id,
      new Set(outputs.map(getGraphViewPhysicalBufferIdentity)).size === outputs.length,
      'output.step, output.diagnostics and output.flags must use distinct buffers'
    );
    validateGraphOutputsDisjointFromInputs(
      id,
      {
        'output.step': output.step,
        'output.diagnostics': output.diagnostics,
        'output.flags': output.flags
      },
      {
        cameraPositions: snapshot.cameraPositions,
        observations: snapshot.observations,
        mask: snapshot.mask,
        damping: snapshot.damping,
        parameters: snapshot.parameters
      }
    );
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    this.id = id;
    this.props = Object.freeze({...snapshot, spatialContext, output: Object.freeze(output)});
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {props, id} = this;
    const bindings = [
      {name: 'cameraPositions', view: props.cameraPositions, type: 'f32', access: 'read'},
      {name: 'observations', view: props.observations, type: 'f32', access: 'read'},
      {name: 'mask', view: props.mask, type: 'u32', access: 'read'},
      {name: 'damping', view: props.damping, type: 'f32', access: 'read'},
      {name: 'parameters', view: props.parameters, type: 'u32', access: 'read'},
      {name: 'step', view: props.output.step, type: 'f32', access: 'read_write'},
      {name: 'diagnostics', view: props.output.diagnostics, type: 'f32', access: 'read_write'},
      {name: 'flags', view: props.output.flags, type: 'u32', access: 'read_write'}
    ] as const;
    validateGraphViewsBelongToGraph(
      id,
      graph,
      bindings.map(binding => binding.view)
    );
    for (const {name, view} of bindings) {
      const prefixBytes = getViewElementOffset(view) * Uint32Array.BYTES_PER_ELEMENT;
      validateGPUStorageBindingByteLength(
        graph.device,
        id,
        name,
        prefixBytes + view.length * view.rowByteLength,
        'reduce batchCount or observationCount, or use a device with a larger binding limit'
      );
    }
    return [
      createWGSLKernelNode(graph, {
        id: `${id}-step`,
        operation: 'GPUPoseLeastSquares',
        bindings,
        // contract-allow: single-invocation Reference-tier pose rows: 64 observation slots and a 6 by 6 solve.
        invocationCount: props.batchCount,
        constants: {OBSERVATION_COUNT: props.observationCount},
        declarations: POSE_LEAST_SQUARES_DECLARATIONS,
        body: POSE_LEAST_SQUARES_BODY
      })
    ];
  }
}
