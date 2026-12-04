// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {resolveGPUSpatialContext, type GPUSpatialContext} from '../../contracts/spatial-context';
import {
  GPUContributorOperation,
  validateOperationGraphNames
} from '../../operations/gpu-contributor-operation';
import {captureConstructionFields} from '../construction-snapshot';
import {validateRequirement} from '../gpu-contributor-utils';
import {GPUPoseLeastSquares} from './gpu-pose-least-squares';
import {
  POSE_LEAST_SQUARES_ID,
  POSE_STEP_COMPONENT_COUNT,
  validateGPUPoseLeastSquaresShape,
  type PoseLeastSquaresShape
} from './pose-least-squares-parameters';

/** Same graph value names and row shapes for the GPU operation and its CPU twin. */
export type PoseLeastSquaresOperationProps = PoseLeastSquaresShape & {
  id?: string;
  spatialContext?: GPUSpatialContext;
  cameraPositions: string;
  observations: string;
  mask: string;
  damping: string;
  parameters: string;
  output: {step: string; diagnostics: string; flags: string};
};

/** @internal Capture the shape, context and port maps before either graph form can defer work. */
export function getPoseLeastSquaresOperationPorts(props: PoseLeastSquaresOperationProps) {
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
  validateRequirement(
    id,
    snapshot.output != null && typeof snapshot.output === 'object',
    'output must supply step, diagnostics and flags graph value names'
  );
  const {step, diagnostics, flags} = captureConstructionFields(snapshot.output, [
    'step',
    'diagnostics',
    'flags'
  ]);
  // Materialize even omitted names, so the shared validator checks every required port.
  const output = {step, diagnostics, flags};
  const inputs = {
    cameraPositions: snapshot.cameraPositions,
    observations: snapshot.observations,
    mask: snapshot.mask,
    damping: snapshot.damping,
    parameters: snapshot.parameters
  };
  validateOperationGraphNames(id, inputs, output);
  return {
    id,
    inputs,
    output,
    shape: {batchCount: snapshot.batchCount, observationCount: snapshot.observationCount},
    spatialContext
  };
}

/** GPUGraph operation for one GPU pose attempt. Shape and port names are compile-time. */
export class GPUPoseLeastSquaresOperation extends GPUContributorOperation {
  constructor(props: PoseLeastSquaresOperationProps) {
    const {id, inputs, output, shape, spatialContext} = getPoseLeastSquaresOperationPorts(props);
    validateGPUPoseLeastSquaresShape(id, shape);
    super({
      id,
      inputs,
      outputs: {
        step: {
          value: output.step,
          format: 'float32',
          length: shape.batchCount * POSE_STEP_COMPONENT_COUNT
        },
        diagnostics: {value: output.diagnostics, format: 'float32x4', length: shape.batchCount},
        flags: {value: output.flags, format: 'uint32', length: shape.batchCount}
      },
      createContributor: getView =>
        new GPUPoseLeastSquares({
          id,
          ...shape,
          spatialContext,
          cameraPositions: getView('cameraPositions', 'float32x3'),
          observations: getView('observations', 'float32x2'),
          mask: getView('mask', 'uint32'),
          damping: getView('damping', 'float32'),
          parameters: getView('parameters', 'float32'),
          output: {
            step: getView<'float32'>('step'),
            diagnostics: getView<'float32x4'>('diagnostics'),
            flags: getView<'uint32'>('flags')
          }
        })
    });
  }
}
