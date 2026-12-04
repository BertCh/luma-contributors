// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUSpatialContext} from '../../analysis-core/contracts/spatial-context';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {solveCPUEquilibratedSystem} from '../../analysis-core/kernels/cpu-equilibrated-solve';
import type {RPC00BResult} from '../rpc-model/rpc-model-reference';
import {
  getRPC00BLocalImageOffset,
  normalizeRPC00BGround,
  type RPC00BGround,
  type RPC00BLineSample
} from '../rpc-model/rpc-model-parameters';
import {
  resolveRPCCamera,
  resolveRPCTransformContext,
  RPC_TRANSFORM_DEFAULT_MAXIMUM_REPROJECTION_RESIDUAL,
  RPC_TRANSFORM_MAXIMUM_TRIAL_COUNT,
  RPC_TRANSFORM_MINIMUM_JACOBIAN_PIVOT_RATIO,
  validateRPCInverseLimits,
  type RPC00BTransformProps
} from './rpc-transform-parameters';
import {evaluateRPCAxis, evaluateRPC00BBasis} from '../rpc-model/rpc-model-polynomials';

type ProjectedPoint = {
  lineSample: RPC00BLineSample;
  jacobian: readonly [number, number, number, number];
};

type RPCJacobianSolve =
  | {kind: 'singular'}
  | {kind: 'nonfinite'}
  | {kind: 'regular'; solution?: Float64Array};

/** @internal Use a zero right-hand side when only checking Jacobian acceptance. */
export function solveRPCJacobian(
  jacobian: ProjectedPoint['jacobian'],
  pixelError: RPC00BLineSample = [0, 0]
): RPCJacobianSolve {
  const [lineLongitude, lineLatitude, sampleLongitude, sampleLatitude] = jacobian;
  const lineScale = Math.max(Math.abs(lineLongitude), Math.abs(lineLatitude));
  const sampleScale = Math.max(Math.abs(sampleLongitude), Math.abs(sampleLatitude));
  if (!Number.isFinite(lineScale) || !Number.isFinite(sampleScale)) return {kind: 'nonfinite'};
  if (lineScale === 0 || sampleScale === 0) return {kind: 'singular'};

  // A change in pixel scales alone should not turn two independent directions into a singular system.
  const {solution, pivotRatio} = solveCPUEquilibratedSystem(
    new Float64Array([
      lineLongitude / lineScale,
      lineLatitude / lineScale,
      sampleLongitude / sampleScale,
      sampleLatitude / sampleScale
    ]),
    new Float64Array([pixelError[0] / lineScale, pixelError[1] / sampleScale]),
    RPC_TRANSFORM_MINIMUM_JACOBIAN_PIVOT_RATIO
  );
  return pivotRatio < RPC_TRANSFORM_MINIMUM_JACOBIAN_PIVOT_RATIO
    ? {kind: 'singular'}
    : {kind: 'regular', solution};
}

export type CPURPCInverseStatus = {
  /** Number of accepted Newton updates, excluding rejected backtracking trials. */
  iterationCount: number;
  converged: 0 | 1;
  iterationLimitReached: 0 | 1;
  singularJacobian: 0 | 1;
  /** The solve stalled, or a converged estimate failed graph publication on a numeric limit. */
  stalled: 0 | 1;
};

export type CPURPCInverseResult = {
  /** Last usable estimate and the input height. All three words are NaN when validity is zero. */
  ground: RPC00BGround;
  /** Euclidean distance in pixels from reprojected ground to the requested line/sample. */
  reprojectionResidual: number;
  /** One if the estimate has a finite reprojection residual. Use status.converged to accept it. */
  validity: 0 | 1;
  status: CPURPCInverseStatus;
};

/** @internal Shares projection and inverse evaluation with the mixed graph adapter. */
export function createRPCTransform(inputProps: RPC00BTransformProps) {
  const {
    id = 'rpc-transform',
    model: suppliedModel,
    spatialContext: suppliedContext,
    imageOrigin: suppliedImageOrigin,
    pixelInterpretation,
    denominatorTolerance: suppliedDenominatorTolerance,
    maximumIterations = 20,
    maximumReprojectionResidual = RPC_TRANSFORM_DEFAULT_MAXIMUM_REPROJECTION_RESIDUAL
  } = captureConstructionFields(inputProps, [
    'id',
    'model',
    'spatialContext',
    'imageOrigin',
    'pixelInterpretation',
    'denominatorTolerance',
    'maximumIterations',
    'maximumReprojectionResidual'
  ]);
  const spatialContext = resolveRPCTransformContext(id, suppliedContext);
  const {model, imageOrigin, pixelShift, denominatorTolerance} = resolveRPCCamera(
    id,
    suppliedModel,
    suppliedImageOrigin,
    pixelInterpretation,
    suppliedDenominatorTolerance
  );
  validateRPCInverseLimits(id, maximumIterations, maximumReprojectionResidual);
  const localImageOffset = getRPC00BLocalImageOffset(model.imageOffset, imageOrigin, pixelShift);

  function geographicToPixel(ground: RPC00BGround): RPC00BResult {
    const projected = project(ground);
    return projected
      ? {lineSample: projected.lineSample, validity: 1}
      : {lineSample: [NaN, NaN], validity: 0};
  }

  function pixelToGeographic(lineSample: RPC00BLineSample, height: number): CPURPCInverseResult {
    const {groundOffset, groundScale} = model;
    let ground: RPC00BGround = [groundOffset[0], groundOffset[1], height];
    let projected = project(ground);
    let residual = projected ? getRPCReprojectionResidual(projected.lineSample, lineSample) : NaN;
    const status: CPURPCInverseStatus = {
      iterationCount: 0,
      converged: 0,
      iterationLimitReached: 0,
      singularJacobian: 0,
      stalled: 0
    };
    if (!projected || !Number.isFinite(residual)) {
      return {ground: [NaN, NaN, NaN], reprojectionResidual: NaN, validity: 0, status};
    }
    while (true) {
      const solve = solveRPCJacobian(projected.jacobian, [
        lineSample[0] - projected.lineSample[0],
        lineSample[1] - projected.lineSample[1]
      ]);
      if (solve.kind === 'nonfinite') {
        status.stalled = 1;
        break;
      }
      if (solve.kind === 'singular') {
        status.singularJacobian = 1;
        break;
      }
      if (residual <= maximumReprojectionResidual) {
        status.converged = 1;
        break;
      }
      if (status.iterationCount === maximumIterations) {
        status.iterationLimitReached = 1;
        break;
      }
      const {solution} = solve;
      if (!solution || !solution.every(Number.isFinite)) {
        status.stalled = 1;
        break;
      }

      // Try a full Newton update first and halve it up to seven times. Evaluate each
      // candidate at the actual binary64 ground coordinates that would be returned.
      let accepted = false;
      for (let trialIndex = 0; trialIndex < RPC_TRANSFORM_MAXIMUM_TRIAL_COUNT; trialIndex++) {
        const stepScale = 2 ** -trialIndex;
        const candidate: RPC00BGround = [
          ground[0] + solution[0] * stepScale * groundScale[0],
          ground[1] + solution[1] * stepScale * groundScale[1],
          height
        ];
        // Stay on the continuous branch about the camera longitude. Forward evaluation
        // accepts the equivalent longitude across the antimeridian through rpc-model.
        if (Math.abs(candidate[0] - groundOffset[0]) > 270) continue;
        const candidateProjection = project(candidate);
        if (!candidateProjection) continue;
        const candidateResidual = getRPCReprojectionResidual(
          candidateProjection.lineSample,
          lineSample
        );
        if (candidateResidual < residual) {
          ground = candidate;
          projected = candidateProjection;
          residual = candidateResidual;
          status.iterationCount++;
          accepted = true;
          break;
        }
      }
      if (!accepted) {
        status.stalled = 1;
        break;
      }
    }
    return {ground, reprojectionResidual: residual, validity: 1, status};
  }

  function project(ground: RPC00BGround): ProjectedPoint | undefined {
    const [longitude, latitude, height] = normalizeRPC00BGround(model, ground);
    if (!Number.isFinite(longitude) || !Number.isFinite(latitude) || !Number.isFinite(height)) {
      return undefined;
    }
    const basis = evaluateRPC00BBasis(longitude, latitude, height);
    const line = evaluateRPCAxis(
      basis,
      model.lineNumerator,
      model.lineDenominator,
      denominatorTolerance,
      model.imageScale[0],
      localImageOffset[0]
    );
    const sample = evaluateRPCAxis(
      basis,
      model.sampleNumerator,
      model.sampleDenominator,
      denominatorTolerance,
      model.imageScale[1],
      localImageOffset[1]
    );
    if (!line || !sample) return undefined;
    return {
      lineSample: [line.value, sample.value],
      jacobian: [
        line.longitudeSlope,
        line.latitudeSlope,
        sample.longitudeSlope,
        sample.latitudeSlope
      ]
    };
  }

  return {id, spatialContext, geographicToPixel, pixelToGeographic, project};
}

/** @internal Euclidean residual in line/sample pixel space. */
export function getRPCReprojectionResidual(
  projected: RPC00BLineSample,
  requested: RPC00BLineSample
): number {
  return Math.hypot(projected[0] - requested[0], projected[1] - requested[1]);
}

/**
 * One immutable RPC00B camera for binary64 geographic/pixel-center point transformations.
 * Camera, context and limits are captured at construction. Points and heights are per call.
 * Nonfinite binary64 intermediates, including the unscaled rational quotient, can prevent
 * projection even when the mathematical pixel coordinate is finite.
 */
export class RPC00BTransform {
  readonly id: string;
  readonly spatialContext: GPUSpatialContext;
  private readonly transform: ReturnType<typeof createRPCTransform>;

  constructor(inputProps: RPC00BTransformProps) {
    this.transform = createRPCTransform(inputProps);
    this.id = this.transform.id;
    this.spatialContext = this.transform.spatialContext;
  }

  /** Maps [longitude, latitude, ellipsoidal height] to tile-relative [line, sample]. */
  geographicToPixel(ground: RPC00BGround): RPC00BResult {
    return this.transform.geographicToPixel(ground);
  }

  /** Inverts a tile-relative line/sample coordinate on the constant ellipsoidal-height surface. */
  pixelToGeographic(lineSample: RPC00BLineSample, height: number): CPURPCInverseResult {
    return this.transform.pixelToGeographic(lineSample, height);
  }
}
