// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {resolveGPUSpatialContext} from '../../analysis-core/contracts/spatial-context';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateRequirement,
  validateStatusFields
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {GPUContributorOperation} from '../../analysis-core/operations/gpu-contributor-operation';
import {
  GPUPointCloudPlaneSegmentation,
  PLANE_SEGMENTATION_STATUS_FIELDS,
  type GPUPointCloudPlaneSegmentationOutput,
  type GPUPointCloudPlaneSegmentationProps,
  type GPUPointCloudPlaneSegmentationStatus
} from './gpu-pointcloud-plane-segmentation';
import {
  GPU_POINT_CLOUD_PLANE_SEGMENTATION_MAXIMUM_ITERATIONS,
  GPU_POINT_CLOUD_PLANE_SEGMENTATION_MAXIMUM_ROWS,
  PLANE_SEGMENTATION_ID,
  packPlaneSegmentationParameters
} from './plane-segmentation-parameters';

/** Named GPUGraph values for single-plane segmentation. */
export type PointCloudPlaneSegmentationOperationProps = Pick<
  GPUPointCloudPlaneSegmentationProps,
  | 'id'
  | 'spatialContext'
  | 'maximumIterations'
  | 'seed'
  | 'distanceThreshold'
  | 'maximumNormalAngleDegrees'
> & {
  positions: string;
  mask?: string;
  normals?: string;
  normalStatus?: string;
  parameters?: string;
  /** Allocated length of the compact row destination. Zero still publishes support. */
  sourceRowCapacity: number;
  output: {
    [Field in Exclude<keyof GPUPointCloudPlaneSegmentationOutput, 'status'>]: string;
  } & {
    status: Record<keyof GPUPointCloudPlaneSegmentationStatus, string>;
  };
};

/** Declares the packed result of plane segmentation as named graph values. */
export class GPUPointCloudPlaneSegmentationOperation extends GPUContributorOperation {
  constructor(inputProps: PointCloudPlaneSegmentationOperationProps) {
    const props = captureConstructionFields(inputProps, [
      'id',
      'spatialContext',
      'maximumIterations',
      'seed',
      'distanceThreshold',
      'maximumNormalAngleDegrees',
      'positions',
      'mask',
      'normals',
      'normalStatus',
      'parameters',
      'sourceRowCapacity',
      'output'
    ]);
    const id = props.id ?? PLANE_SEGMENTATION_ID;
    const spatialContext = resolveGPUSpatialContext(id, props.spatialContext, {
      coordinateSpaces: ['planar'],
      metrics: ['native'],
      measure: 'distance'
    });
    validateCapacity(
      id,
      'sourceRowCapacity',
      props.sourceRowCapacity,
      0,
      GPU_POINT_CLOUD_PLANE_SEGMENTATION_MAXIMUM_ROWS
    );
    validateCapacity(
      id,
      'maximumIterations',
      props.maximumIterations ?? 128,
      1,
      GPU_POINT_CLOUD_PLANE_SEGMENTATION_MAXIMUM_ITERATIONS
    );
    validateRequirement(
      id,
      props.normalStatus === undefined || props.normals !== undefined,
      'normalStatus requires normals'
    );
    validateRequirement(
      id,
      props.maximumNormalAngleDegrees === undefined || props.normals !== undefined,
      'maximumNormalAngleDegrees requires normals'
    );
    packPlaneSegmentationParameters(id, props);
    validateRequirement(
      id,
      props.output && typeof props.output === 'object',
      'output must name graph values'
    );
    const output = captureConstructionFields(props.output, [
      'sourceRows',
      'coefficients',
      'anchor',
      'rootMeanSquareError',
      'validity',
      'status'
    ]);
    validateRequirement(
      id,
      output.status && typeof output.status === 'object',
      'output.status must name graph values'
    );
    validateStatusFields(
      id,
      output.status,
      PLANE_SEGMENTATION_STATUS_FIELDS,
      key => `output.status.${String(key)} is unsupported`
    );
    const status = captureConstructionFields(output.status, PLANE_SEGMENTATION_STATUS_FIELDS);
    super({
      id,
      inputs: {
        positions: props.positions,
        ...(props.mask === undefined ? {} : {mask: props.mask}),
        ...(props.normals === undefined ? {} : {normals: props.normals}),
        ...(props.normalStatus === undefined ? {} : {normalStatus: props.normalStatus}),
        ...(props.parameters === undefined ? {} : {parameters: props.parameters})
      },
      outputs: {
        sourceRows: {value: output.sourceRows, format: 'uint32', length: props.sourceRowCapacity},
        coefficients: {value: output.coefficients, format: 'float32x4', length: 1},
        anchor: {value: output.anchor, format: 'float32x3', length: 1},
        rootMeanSquareError: {value: output.rootMeanSquareError, format: 'float32', length: 1},
        validity: {value: output.validity, format: 'uint32', length: 1},
        ...Object.fromEntries(
          PLANE_SEGMENTATION_STATUS_FIELDS.map(field => [
            field,
            {value: status[field], format: 'uint32' as const, length: 1}
          ])
        )
      },
      emptyOutputPorts: ['sourceRows'],
      createContributor: getView =>
        new GPUPointCloudPlaneSegmentation({
          id,
          spatialContext,
          maximumIterations: props.maximumIterations,
          seed: props.seed,
          distanceThreshold: props.distanceThreshold,
          maximumNormalAngleDegrees: props.maximumNormalAngleDegrees,
          positions: getView('positions', 'float32x3'),
          mask: props.mask === undefined ? undefined : getView('mask', 'uint32'),
          normals: props.normals === undefined ? undefined : getView('normals', 'float32x3'),
          normalStatus:
            props.normalStatus === undefined ? undefined : getView('normalStatus', 'uint32'),
          parameters: props.parameters === undefined ? undefined : getView('parameters', 'uint32'),
          output: {
            sourceRows: getView('sourceRows', 'uint32'),
            coefficients: getView('coefficients', 'float32x4'),
            anchor: getView('anchor', 'float32x3'),
            rootMeanSquareError: getView('rootMeanSquareError', 'float32'),
            validity: getView('validity', 'uint32'),
            status: {
              count: getView('count', 'uint32'),
              requiredCount: getView('requiredCount', 'uint32'),
              overflow: getView('overflow', 'uint32'),
              iterationCount: getView('iterationCount', 'uint32'),
              converged: getView('converged', 'uint32'),
              iterationLimitReached: getView('iterationLimitReached', 'uint32'),
              approximation: getView('approximation', 'uint32'),
              code: getView('code', 'uint32')
            }
          }
        })
    });
  }
}
