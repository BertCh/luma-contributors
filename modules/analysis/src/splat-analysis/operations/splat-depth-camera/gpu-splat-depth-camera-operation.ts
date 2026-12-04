// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../../analysis-core/contracts/spatial-context';
import {
  captureConstructionFields,
  snapshotConstructionSpatialContext
} from '../../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateRequirement,
  validateStatusFields
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {GPUContributorOperation} from '../../../analysis-core/operations/gpu-contributor-operation';
import {GPU_SPLAT_MAXIMUM_RAY_COUNT} from '../gpu-splat-raycast';
import {GPUSplatDepthCamera} from './gpu-splat-depth-camera';
import {SPLAT_DEPTH_CAMERA_ID} from './splat-depth-camera-parameters';

/** Graph value names for the same packed inputs and outputs as GPUSplatDepthCamera. */
export type SplatDepthCameraOperationProps = {
  id?: string;
  spatialContext?: GPUSpatialContext;
  rayCount: number;
  directions: string;
  cameraForward?: string;
  raycast: {
    hitDistances: string;
    hitNormals: string;
    rowStatus: string;
    status: {candidateOverflow: string};
  };
  parameters: string;
  output: {
    range: string;
    axialDepth?: string;
    incidenceAngle: string;
    validity: string;
    status: {candidateOverflow: string; complete: string};
  };
};

/** Mixed-graph form. Port names, view shapes and the coordinate model are compile-time. */
export class GPUSplatDepthCameraOperation extends GPUContributorOperation {
  constructor(props: SplatDepthCameraOperationProps) {
    const captured = captureConstructionFields(props, [
      'id',
      'spatialContext',
      'rayCount',
      'directions',
      'cameraForward',
      'raycast',
      'parameters',
      'output'
    ]);
    const {
      id = SPLAT_DEPTH_CAMERA_ID,
      rayCount,
      directions,
      cameraForward,
      raycast,
      parameters,
      output
    } = captured;
    validateCapacity(id, 'rayCount', rayCount, 0, GPU_SPLAT_MAXIMUM_RAY_COUNT);
    const spatialContext = snapshotConstructionSpatialContext(
      resolveGPUSpatialContext(`${id} spatialContext`, captured.spatialContext, {
        coordinateSpaces: ['planar'],
        metrics: ['native'],
        measure: 'distance'
      })
    );
    validateRequirement(
      id,
      raycast != null && typeof raycast === 'object',
      'raycast must contain hit and status value names'
    );
    validateRequirement(
      id,
      output != null && typeof output === 'object',
      'output must contain measurement and status value names'
    );
    const inputNames = captureConstructionFields(raycast, [
      'hitDistances',
      'hitNormals',
      'rowStatus',
      'status'
    ]);
    const outputNames = captureConstructionFields(output, [
      'range',
      'axialDepth',
      'incidenceAngle',
      'validity',
      'status'
    ]);
    const {axialDepth} = outputNames;
    validateRequirement(
      id,
      (cameraForward !== undefined) === (axialDepth !== undefined),
      'cameraForward and output.axialDepth must be supplied together'
    );
    validateRequirement(
      id,
      inputNames.status != null && typeof inputNames.status === 'object',
      'raycast.status must contain the candidateOverflow value name'
    );
    validateStatusFields(
      id,
      inputNames.status,
      ['candidateOverflow'],
      field => `raycast.status.${String(field)} must be candidateOverflow`
    );
    validateRequirement(
      id,
      outputNames.status != null && typeof outputNames.status === 'object',
      'output.status must contain two named status values'
    );
    validateStatusFields(
      id,
      outputNames.status,
      ['candidateOverflow', 'complete'],
      field => `output.status.${String(field)} must be one of candidateOverflow, complete`
    );
    const incomingStatus = captureConstructionFields(inputNames.status, ['candidateOverflow']);
    const outgoingStatus = captureConstructionFields(outputNames.status, [
      'candidateOverflow',
      'complete'
    ]);

    super({
      id,
      inputs: {
        directions,
        ...(cameraForward !== undefined ? {cameraForward} : {}),
        parameters,
        hitDistances: inputNames.hitDistances,
        hitNormals: inputNames.hitNormals,
        rowStatus: inputNames.rowStatus,
        incomingLoss: incomingStatus.candidateOverflow
      },
      outputs: {
        range: {value: outputNames.range, format: 'float32', length: rayCount},
        ...(axialDepth !== undefined
          ? {axialDepth: {value: axialDepth, format: 'float32' as const, length: rayCount}}
          : {}),
        incidenceAngle: {value: outputNames.incidenceAngle, format: 'float32', length: rayCount},
        validity: {value: outputNames.validity, format: 'uint32', length: rayCount},
        candidateOverflow: {value: outgoingStatus.candidateOverflow, format: 'uint32', length: 1},
        complete: {value: outgoingStatus.complete, format: 'uint32', length: 1}
      },
      emptyOutputPorts:
        axialDepth === undefined
          ? ['range', 'incidenceAngle', 'validity']
          : ['range', 'incidenceAngle', 'validity', 'axialDepth'],
      createContributor: getView =>
        new GPUSplatDepthCamera({
          id,
          spatialContext,
          directions: getView('directions', 'float32x3'),
          cameraForward:
            cameraForward === undefined ? undefined : getView('cameraForward', 'float32x3'),
          parameters: getView('parameters', 'uint32'),
          raycast: {
            hitDistances: getView('hitDistances', 'float32'),
            hitNormals: getView('hitNormals', 'float32x3'),
            rowStatus: getView('rowStatus', 'uint32'),
            status: {candidateOverflow: getView('incomingLoss', 'uint32')}
          },
          output: {
            range: getView<'float32'>('range'),
            axialDepth: axialDepth === undefined ? undefined : getView('axialDepth', 'float32'),
            incidenceAngle: getView<'float32'>('incidenceAngle'),
            validity: getView<'uint32'>('validity'),
            status: {
              candidateOverflow: getView<'uint32'>('candidateOverflow'),
              complete: getView<'uint32'>('complete')
            }
          }
        })
    });
  }
}
