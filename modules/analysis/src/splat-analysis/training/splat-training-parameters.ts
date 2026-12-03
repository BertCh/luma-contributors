// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';

export const SPLAT_TRAINING_ID = 'gpu-splat-training-step';
export const SPLAT_TRAINING_OPERATION = 'GPUSplatTrainingStep';

/** With the tile and walk limits, keeps the prefix/adjoint tape at or below 32 MiB. */
export const GPU_SPLAT_TRAINING_MAXIMUM_IMAGE_AXIS_PIXELS = 256;
/** Bounds the per-tile broad-phase scan and the dense tile-by-weight reduction. */
export const GPU_SPLAT_TRAINING_MAXIMUM_SPLATS = 256;
/** Bounds the serial walks in the forward and backward pixel kernels. */
export const GPU_SPLAT_TRAINING_MAXIMUM_TILE_SPLATS = 64;
/** Both parameter and physical gradient records contain nine float32 words. */
export const GPU_SPLAT_TRAINING_WEIGHT_LENGTH = 9;

export const SPLAT_TRAINING_TILE_SIZE = 8;
export const SPLAT_TRAINING_SUPPORT_SIGMA = 4;
export const SPLAT_TRAINING_PROJECTED_LENGTH = 10;
// Physical gradient record plus three derivative words for the Cholesky parameterization.
export const SPLAT_TRAINING_PARTIAL_LENGTH = 12;
// Incoming transmittance and the loss cotangent of this slot's alpha.
export const SPLAT_TRAINING_TAPE_LENGTH = 2;

// With these bounds, whitened offsets, precision-weighted offsets and their products are finite
// in float32, even at opposite ends of the image/mean envelope. The same bounds apply on replay.
export const SPLAT_TRAINING_MAXIMUM_COLOR_MAGNITUDE = 16;
export const SPLAT_TRAINING_MAXIMUM_MEAN_MAGNITUDE = 16_384;
export const SPLAT_TRAINING_MAXIMUM_LOGIT_MAGNITUDE = 32;
export const SPLAT_TRAINING_MAXIMUM_LOG_DIAGONAL_MAGNITUDE = 3;
export const SPLAT_TRAINING_MAXIMUM_SKEW_MAGNITUDE = 16;

export type GPUSplatTrainingSplat = {
  /** Linear RGB, each component in [-16, 16]. */
  color: readonly [number, number, number];
  /** Linear opacity strictly between zero and one, encodable as a logit in [-32, 32]. */
  opacity: number;
  /** Projected pixel-space centre [x, y], each coordinate in [-16384, 16384]. */
  mean: readonly [number, number];
  /** Positive-definite covariance in pixel squared units, as [xx, xy, yy]. */
  covariance: readonly [number, number, number];
};

/** Packs one projected splat for an optimizer weight row. The caller supplies depths separately. */
export function getGPUSplatTrainingStepWeightValues(splat: GPUSplatTrainingSplat): Float32Array {
  const {color, opacity, mean, covariance} = splat;
  for (const [name, tuple, length] of [
    ['color', color, 3],
    ['mean', mean, 2],
    ['covariance', covariance, 3]
  ] as const) {
    validateRequirement(
      SPLAT_TRAINING_ID,
      tuple?.length === length,
      `splat.${name} must have exactly ${length} components`
    );
  }
  const [varianceX, covarianceXY, varianceY] = covariance;
  const diagonalX = Math.sqrt(varianceX);
  const skew = covarianceXY / diagonalX;
  const diagonalY = Math.sqrt(varianceY - skew * skew);
  validateRequirement(
    SPLAT_TRAINING_ID,
    Number.isFinite(diagonalX) && diagonalX > 0 && Number.isFinite(diagonalY) && diagonalY > 0,
    'splat.covariance must be finite and positive definite'
  );
  validateRequirement(
    SPLAT_TRAINING_ID,
    opacity > 0 && opacity < 1,
    'splat.opacity must be in (0, 1)'
  );
  const values = new Float32Array([
    color[0],
    color[1],
    color[2],
    Math.log(opacity) - Math.log1p(-opacity),
    mean[0],
    mean[1],
    Math.log(diagonalX),
    skew,
    Math.log(diagonalY)
  ]);
  const bounds = [
    ['color[0]', SPLAT_TRAINING_MAXIMUM_COLOR_MAGNITUDE],
    ['color[1]', SPLAT_TRAINING_MAXIMUM_COLOR_MAGNITUDE],
    ['color[2]', SPLAT_TRAINING_MAXIMUM_COLOR_MAGNITUDE],
    ['opacityLogit', SPLAT_TRAINING_MAXIMUM_LOGIT_MAGNITUDE],
    ['mean[0]', SPLAT_TRAINING_MAXIMUM_MEAN_MAGNITUDE],
    ['mean[1]', SPLAT_TRAINING_MAXIMUM_MEAN_MAGNITUDE],
    ['logDiagonalX', SPLAT_TRAINING_MAXIMUM_LOG_DIAGONAL_MAGNITUDE],
    ['skew', SPLAT_TRAINING_MAXIMUM_SKEW_MAGNITUDE],
    ['logDiagonalY', SPLAT_TRAINING_MAXIMUM_LOG_DIAGONAL_MAGNITUDE]
  ] as const;
  for (const [index, [name, limit]] of bounds.entries()) {
    validateRequirement(
      SPLAT_TRAINING_ID,
      Math.abs(values[index]) <= limit,
      `splat.${name} must be finite and in [-${limit}, ${limit}] in float32`
    );
  }
  return values;
}
