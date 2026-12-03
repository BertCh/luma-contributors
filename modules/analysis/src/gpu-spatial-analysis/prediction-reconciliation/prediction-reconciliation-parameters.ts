// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  validateFiniteNumber,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {AnalysisValidationError} from '../../analysis-core/kernels/analysis-validation-error';
import {
  GPU_FEATURE_CONFLATION_PARAMETER_LENGTH,
  getGPUFeatureConflationParameterValues,
  type GPUFeatureConflationParameters
} from '../feature-conflation/index';
import {
  FEATURE_CONFLATION_ID,
  MAXIMUM_COORDINATE_MAGNITUDE
} from '../feature-conflation/feature-conflation-parameters';

export const PREDICTION_RECONCILIATION_ID = 'GPUPredictionReconciliation';
// Bounds conflation preparation, index sizes and feature outputs.
export const MAXIMUM_FEATURES_PER_SIDE = 16384;

export type GPUPredictionReconciliationParameters = {
  conflation?: GPUFeatureConflationParameters;
  /** Exclusive centroid displacement threshold, in native units. Default 0.05. */
  maximumUnshiftedDistance?: number;
  /** Exclusive aligned boundary deviation threshold, in native units. Default 0.1. */
  maximumUnreshapedDistance?: number;
};

export const SHIFT_THRESHOLD_INDEX = GPU_FEATURE_CONFLATION_PARAMETER_LENGTH;
export const SHAPE_THRESHOLD_INDEX = SHIFT_THRESHOLD_INDEX + 1;
export const GPU_PREDICTION_RECONCILIATION_PARAMETER_LENGTH = SHAPE_THRESHOLD_INDEX + 1;
export const GPU_PREDICTION_RECONCILIATION_RASTER_PARAMETER_LENGTH = 18;

// Covers the maximum centroid and boundary displacements within the conflation coordinate domain.
export const MAXIMUM_CHANGE_DISTANCE = 4 * MAXIMUM_COORDINATE_MAGNITUDE;
// Forward axes bound determinant, edge, and origin products in float32.
export const MAXIMUM_RASTER_ORIGIN = 2 ** 60;
export const MAXIMUM_RASTER_AXIS = 2 ** 40;
export const MINIMUM_RASTER_AXIS = 2 ** -40;

/** Layout: the conflation parameter prefix, then the shift and shape distance thresholds. */
export function getGPUPredictionReconciliationParameterValues(
  parameters: GPUPredictionReconciliationParameters = {}
): Float32Array {
  const id = PREDICTION_RECONCILIATION_ID;
  const maximumUnshiftedDistance = parameters.maximumUnshiftedDistance ?? 0.05;
  const maximumUnreshapedDistance = parameters.maximumUnreshapedDistance ?? 0.1;
  validateFiniteNumber(
    id,
    'maximumUnshiftedDistance',
    maximumUnshiftedDistance,
    0,
    MAXIMUM_CHANGE_DISTANCE
  );
  validateFiniteNumber(
    id,
    'maximumUnreshapedDistance',
    maximumUnreshapedDistance,
    0,
    MAXIMUM_CHANGE_DISTANCE
  );
  const values = new Float32Array(GPU_PREDICTION_RECONCILIATION_PARAMETER_LENGTH);
  try {
    values.set(getGPUFeatureConflationParameterValues(parameters.conflation));
  } catch (error) {
    if (!(error instanceof AnalysisValidationError) || error.id !== FEATURE_CONFLATION_ID) {
      throw error;
    }
    throw new AnalysisValidationError(
      id,
      `conflation.${error.message.slice(FEATURE_CONFLATION_ID.length + 1)}`,
      {
        code: error.code,
        path: `conflation.${error.path}`,
        received: error.received,
        expected: error.expected
      }
    );
  }
  values[SHIFT_THRESHOLD_INDEX] = maximumUnshiftedDistance;
  values[SHAPE_THRESHOLD_INDEX] = maximumUnreshapedDistance;
  return values;
}

/**
 * Packs six forward coefficients as three planes of float32 high and residual words.
 * Word order within each plane is origin x/y, then the two world-axis rows.
 */
export function getGPUPredictionReconciliationRasterParameterValues(
  grid: Pick<GPURasterMetadata, 'affine'>
): Float32Array {
  const id = PREDICTION_RECONCILIATION_ID;
  const affine = grid.affine;
  validateRequirement(
    id,
    affine.length === 6 && affine.every(Number.isFinite),
    'grid.affine must contain six finite values'
  );
  const [columnX, rowX, originX, columnY, rowY, originY] = affine;
  validateFiniteNumber(
    id,
    'grid.affine origin x',
    originX,
    -MAXIMUM_RASTER_ORIGIN,
    MAXIMUM_RASTER_ORIGIN
  );
  validateFiniteNumber(
    id,
    'grid.affine origin y',
    originY,
    -MAXIMUM_RASTER_ORIGIN,
    MAXIMUM_RASTER_ORIGIN
  );
  const axes = [columnX, rowX, columnY, rowY];
  validateRequirement(
    id,
    axes.every(
      value =>
        value === 0 ||
        (Math.abs(value) >= MINIMUM_RASTER_AXIS && Math.abs(value) <= MAXIMUM_RASTER_AXIS)
    ),
    `grid.affine forward axes must be zero or have magnitude in [${MINIMUM_RASTER_AXIS}, ${MAXIMUM_RASTER_AXIS}]`
  );
  validateRequirement(
    id,
    columnX * rowY !== rowX * columnY,
    'grid.affine must have a nonzero determinant'
  );
  const coefficients = [originX, originY, ...axes];
  const words = Float32Array.from(coefficients);
  const residual = coefficients.map((value, index) => value - words[index]);
  const residualWords = Float32Array.from(residual);
  const tail = residual.map((value, index) => value - residualWords[index]);
  validateRequirement(
    id,
    tail.every(value => Math.fround(value) === value),
    'grid.affine coefficients must be representable in three float32 words'
  );
  return Float32Array.of(...words, ...residualWords, ...tail);
}
