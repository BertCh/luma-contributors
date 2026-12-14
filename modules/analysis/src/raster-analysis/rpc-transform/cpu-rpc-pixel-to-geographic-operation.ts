// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {CPUAnalysisOperation} from '../../analysis-core/operations/cpu-analysis-operation';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {getCPUOperationFloat32Rows} from '../../analysis-core/operations/cpu-operation-rows';
import {validateOperationGraphNames} from '../../analysis-core/operations/gpu-contributor-operation';
import {
  createRPCTransform,
  getRPCReprojectionResidual,
  solveRPCJacobian,
  type CPURPCInverseStatus
} from './cpu-rpc-transform';
import {
  CPU_RPC_TRANSFORM_MAXIMUM_POINT_COUNT,
  RPC_TRANSFORM_DEFAULT_MAXIMUM_REPROJECTION_RESIDUAL,
  type RPC00BTransformProps
} from './rpc-transform-parameters';

export type CPURPCPixelToGeographicOperationProps = RPC00BTransformProps & {
  pointCount: number;
  /** float32x2 in tile-relative, pixel-center [line, sample] order. */
  lineSample: string;
  /** One float32 ellipsoidal height in meters per pixel. */
  ellipsoidalHeights: string;
  output: {
    /** float32x3 in [longitude, latitude, ellipsoidal height] order. */
    ground: string;
    reprojectionResidual: string;
    validity: string;
    /** Point-aligned uint32 diagnostic columns. */
    status: {[Field in keyof CPURPCInverseStatus]: string};
  };
};

/** Dense input-aligned results of the CPU fixed-height inverse camera transform. */
export type CPURPCPixelToGeographicResult = {
  /** float32x3 rows in [longitude, latitude, ellipsoidal height] order; NaN where invalid. */
  ground: Float32Array;
  /** Euclidean pixel residual of the returned float32 point; NaN where invalid. */
  reprojectionResidual: Float32Array;
  /** 1 where a finite ground point was returned, otherwise 0. */
  validity: Uint32Array;
  /** Point-aligned uint32 diagnostic columns. */
  status: {[Field in keyof CPURPCInverseStatus]: Uint32Array};
};

/**
 * Array form of {@link CPURPCPixelToGeographicOperation}: inverts float32x2 tile-relative
 * [line, sample] rows on one ellipsoidal height per point.
 */
export function computeRPCPixelToGeographicOnCPU(
  lineSample: Float32Array,
  height: Float32Array,
  props: RPC00BTransformProps
): CPURPCPixelToGeographicResult {
  const id = props.id ?? 'rpc-pixel-to-geographic';
  validateRequirement(
    id,
    lineSample.length % 2 === 0,
    'lineSample must contain whole float32x2 rows'
  );
  const pointCount = lineSample.length / 2;
  validateCapacity(id, 'pointCount', pointCount, 0, CPU_RPC_TRANSFORM_MAXIMUM_POINT_COUNT);
  validateRequirement(
    id,
    height.length === pointCount,
    'height must contain one float32 per lineSample row'
  );
  const {maximumReprojectionResidual = RPC_TRANSFORM_DEFAULT_MAXIMUM_REPROJECTION_RESIDUAL} = props;
  const camera = createRPCTransform({...props, id});
  return invertRPCPixelRows(camera, lineSample, height, pointCount, maximumReprojectionResidual);
}

function invertRPCPixelRows(
  camera: ReturnType<typeof createRPCTransform>,
  pixels: ArrayLike<number>,
  heights: ArrayLike<number>,
  pointCount: number,
  maximumReprojectionResidual: number
): CPURPCPixelToGeographicResult {
  const grounds = new Float32Array(3 * pointCount).fill(NaN);
  const residuals = new Float32Array(pointCount).fill(NaN);
  const validity = new Uint32Array(pointCount);
  const iterationCount = new Uint32Array(pointCount);
  const converged = new Uint32Array(pointCount);
  const iterationLimitReached = new Uint32Array(pointCount);
  const singularJacobian = new Uint32Array(pointCount);
  const stalled = new Uint32Array(pointCount);
  for (let pointIndex = 0; pointIndex < pointCount; pointIndex++) {
    const pixel = [pixels[2 * pointIndex], pixels[2 * pointIndex + 1]] as const;
    const result = camera.pixelToGeographic(pixel, heights[pointIndex]);
    const hostStatus = result.status;
    iterationCount[pointIndex] = hostStatus.iterationCount;
    iterationLimitReached[pointIndex] = hostStatus.iterationLimitReached;
    singularJacobian[pointIndex] = hostStatus.singularJacobian;
    stalled[pointIndex] = hostStatus.stalled;
    if (!result.validity) continue;

    const publishedGround = [
      Math.fround(result.ground[0]),
      Math.fround(result.ground[1]),
      result.ground[2]
    ] as const;
    const reprojection = camera.project(publishedGround);
    const residual = reprojection
      ? getRPCReprojectionResidual(reprojection.lineSample, pixel)
      : NaN;
    const storedResidual = Math.fround(residual);
    if (!reprojection || !Number.isFinite(storedResidual)) {
      if (hostStatus.converged) stalled[pointIndex] = 1;
      continue;
    }

    grounds.set(publishedGround, 3 * pointIndex);
    residuals[pointIndex] = storedResidual;
    validity[pointIndex] = 1;
    if (!hostStatus.converged) continue;

    // The graph certificate applies to the returned float32 point and residual.
    const jacobian = solveRPCJacobian(reprojection.jacobian);
    if (jacobian.kind === 'singular') {
      singularJacobian[pointIndex] = 1;
    } else if (
      jacobian.kind === 'regular' &&
      residual <= maximumReprojectionResidual &&
      storedResidual <= maximumReprojectionResidual
    ) {
      converged[pointIndex] = 1;
    } else {
      stalled[pointIndex] = 1;
    }
  }
  return {
    ground: grounds,
    reprojectionResidual: residuals,
    validity,
    status: {iterationCount, converged, iterationLimitReached, singularJacobian, stalled}
  };
}

/** Named mixed-graph adapter for the CPU fixed-height inverse camera transform. */
export class CPURPCPixelToGeographicOperation extends CPUAnalysisOperation {
  constructor(inputProps: CPURPCPixelToGeographicOperationProps) {
    const props = captureConstructionFields(inputProps, [
      'id',
      'model',
      'spatialContext',
      'imageOrigin',
      'pixelInterpretation',
      'denominatorTolerance',
      'maximumIterations',
      'maximumReprojectionResidual',
      'pointCount',
      'lineSample',
      'ellipsoidalHeights',
      'output'
    ]);
    const {
      id = 'rpc-pixel-to-geographic',
      pointCount,
      lineSample,
      ellipsoidalHeights,
      maximumReprojectionResidual = RPC_TRANSFORM_DEFAULT_MAXIMUM_REPROJECTION_RESIDUAL
    } = props;
    validateCapacity(id, 'pointCount', pointCount, 0, CPU_RPC_TRANSFORM_MAXIMUM_POINT_COUNT);
    validateRequirement(
      id,
      props.output !== null && typeof props.output === 'object',
      'output must supply ground, reprojectionResidual, validity and status graph names'
    );
    const {
      ground,
      reprojectionResidual,
      validity: validityName,
      status: suppliedStatus
    } = captureConstructionFields(props.output, [
      'ground',
      'reprojectionResidual',
      'validity',
      'status'
    ]);
    validateRequirement(
      id,
      suppliedStatus !== null && typeof suppliedStatus === 'object',
      'output.status must supply iterationCount, converged, iterationLimitReached, ' +
        'singularJacobian and stalled graph names'
    );
    const {iterationCount, converged, iterationLimitReached, singularJacobian, stalled} =
      captureWritableStatusFields(
        id,
        suppliedStatus,
        ['iterationCount', 'converged', 'iterationLimitReached', 'singularJacobian', 'stalled'],
        'output.status',
        'resource-names'
      );
    const output = {ground, reprojectionResidual, validity: validityName};
    const status = {iterationCount, converged, iterationLimitReached, singularJacobian, stalled};
    validateOperationGraphNames(id, {lineSample, ellipsoidalHeights}, {...output, ...status});
    validateRequirement(
      id,
      lineSample !== ellipsoidalHeights,
      'inputs.lineSample and inputs.ellipsoidalHeights must name distinct graph values (float32x2 and float32)'
    );
    const camera = createRPCTransform({...props, id});
    const rowShape = {length: pointCount};
    super({
      id,
      inputs: {lineSample, ellipsoidalHeights},
      outputs: {
        [output.ground]: {type: 'vector', format: 'float32x3', ...rowShape},
        [output.reprojectionResidual]: {type: 'vector', format: 'float32', ...rowShape},
        [output.validity]: {type: 'vector', format: 'uint32', ...rowShape},
        [status.iterationCount]: {type: 'vector', format: 'uint32', ...rowShape},
        [status.converged]: {type: 'vector', format: 'uint32', ...rowShape},
        [status.iterationLimitReached]: {type: 'vector', format: 'uint32', ...rowShape},
        [status.singularJacobian]: {type: 'vector', format: 'uint32', ...rowShape},
        [status.stalled]: {type: 'vector', format: 'uint32', ...rowShape}
      },
      execute({inputs}) {
        const pixels = getCPUOperationFloat32Rows(id, inputs, 'lineSample', 'float32x2');
        const heights = getCPUOperationFloat32Rows(id, inputs, 'ellipsoidalHeights');
        validateRequirement(
          id,
          pixels.length === 2 * pointCount,
          'lineSample must contain pointCount float32x2 rows'
        );
        validateRequirement(
          id,
          heights.length === pointCount,
          'ellipsoidalHeights must contain pointCount float32 rows'
        );
        const {
          ground: grounds,
          reprojectionResidual: residuals,
          validity,
          status: {iterationCount, converged, iterationLimitReached, singularJacobian, stalled}
        } = invertRPCPixelRows(camera, pixels, heights, pointCount, maximumReprojectionResidual);
        return {
          [output.ground]: grounds,
          [output.reprojectionResidual]: residuals,
          [output.validity]: validity,
          [status.iterationCount]: iterationCount,
          [status.converged]: converged,
          [status.iterationLimitReached]: iterationLimitReached,
          [status.singularJacobian]: singularJacobian,
          [status.stalled]: stalled
        };
      }
    });
  }
}
