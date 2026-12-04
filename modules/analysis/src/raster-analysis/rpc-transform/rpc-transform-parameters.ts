// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPU_LONGITUDE_LATITUDE_SPATIAL_CONTEXT,
  GPU_LONGITUDE_LATITUDE_SPATIAL_CONTEXT_SUPPORT,
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import {
  validateCapacity,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  RPC00B_FORWARD_ID,
  snapshotRPC00BModel,
  snapshotRPC00BOptions,
  type RPC00BForwardOptions,
  type RPC00BLineSample,
  type RPC00BModel
} from '../rpc-model/rpc-model-parameters';

// Each accepted Newton update may evaluate eight candidate points in addition to its Jacobian.
export const CPU_RPC_TRANSFORM_MAXIMUM_ITERATIONS = 64;
// The inverse adapter's dense result is 40 bytes per point, or 40 MiB at the cap, before executor copies.
export const CPU_RPC_TRANSFORM_MAXIMUM_POINT_COUNT = 2 ** 20;
export const RPC_TRANSFORM_DEFAULT_MAXIMUM_REPROJECTION_RESIDUAL = 1e-6;
export const RPC_TRANSFORM_MAXIMUM_TRIAL_COUNT = 8;
export const RPC_TRANSFORM_MINIMUM_JACOBIAN_PIVOT_RATIO = 1e-6;

export type RPC00BTransformProps = {
  id?: string;
  model: RPC00BModel;
  /** Geographic coordinates use degrees in the camera datum and ellipsoidal heights in meters. */
  spatialContext?: GPUSpatialContext;
  /** Full-image indices of the tile's first pixel center in line/sample order. Defaults to [0, 0]. */
  imageOrigin?: RPC00BLineSample;
  /** Point pixel centers (default) or area pixel corners, matching GPU RPC00B. */
  pixelInterpretation?: RPC00BForwardOptions['pixelInterpretation'];
  /** Relative cancellation limit for each RPC denominator. Defaults to 1e-6. */
  denominatorTolerance?: number;
  /** Maximum accepted Newton updates per point, from 0 to 64. Defaults to 20. */
  maximumIterations?: number;
  /** Inclusive Euclidean pixel residual for inverse convergence. Defaults to 1e-6 pixels. */
  maximumReprojectionResidual?: number;
};

export function resolveRPCCamera(
  id: string,
  model: RPC00BModel,
  imageOrigin: RPC00BLineSample | undefined,
  pixelInterpretation: RPC00BForwardOptions['pixelInterpretation'],
  denominatorTolerance: number | undefined
) {
  try {
    return {
      model: snapshotRPC00BModel(model),
      ...snapshotRPC00BOptions({imageOrigin, pixelInterpretation, denominatorTolerance})
    };
  } catch (error) {
    const reason = error instanceof Error ? error.message : String(error);
    const prefix = `${RPC00B_FORWARD_ID} `;
    throw new Error(`${id} ${reason.startsWith(prefix) ? reason.slice(prefix.length) : reason}`, {
      cause: error
    });
  }
}

export function resolveRPCTransformContext(
  id: string,
  spatialContext: GPUSpatialContext | undefined
) {
  return resolveGPUSpatialContext(
    `${id} spatialContext`,
    spatialContext ?? GPU_LONGITUDE_LATITUDE_SPATIAL_CONTEXT,
    GPU_LONGITUDE_LATITUDE_SPATIAL_CONTEXT_SUPPORT
  );
}

export function validateRPCInverseLimits(
  id: string,
  maximumIterations: number,
  maximumReprojectionResidual: number
): void {
  validateCapacity(
    id,
    'maximumIterations',
    maximumIterations,
    0,
    CPU_RPC_TRANSFORM_MAXIMUM_ITERATIONS
  );
  validateRequirement(
    id,
    Number.isFinite(maximumReprojectionResidual) && maximumReprojectionResidual >= 0,
    'maximumReprojectionResidual must be finite and greater than or equal to zero pixels'
  );
}
