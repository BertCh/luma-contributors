// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateFiniteNumber,
  validateRequirement
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {getWGSLFloatLiteral} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {IS_FINITE_VALUE_WGSL} from '../../../analysis-core/kernels/wgsl-common';
import {getPerFramePredictionCovarianceWGSL} from '../prediction-covariance';

/** One model in the local kriging covariance layout, with the second word reserved for known mode. */
export const GPU_GLOBAL_KRIGING_PARAMETER_LENGTH = 8;

// Even if WGSL flushes subnormal squares to zero, the resulting distance error is below a
// float32 ulp at unit correlation. The maximum keeps the padded squared radius finite.
const MINIMUM_RANGE = 2 ** -32;
const MAXIMUM_RANGE = 2 ** 60;
// Within this domain axis differences, squared lags between samples and lattice widths fit float32.
export const GLOBAL_KRIGING_MAXIMUM_COORDINATE = 2 ** 60;
const MINIMUM_VARIANCE = 2 ** -126;

/** Isotropic spherical covariance with a process nugget at identical coordinates. */
export type GPUGlobalKrigingCovariance = {
  model: 'spherical';
  /** Positive distance in native planar units at which the covariance becomes zero. */
  range: number;
  /** Partial sill (nonnegative). */
  sill: number;
  /** Process microscale variance, separate from the independent observation errors. Default zero. */
  nugget?: number;
};

/** Packs `[1, mean, 0, 0, 0, nugget, sill, range]` for a float32 GPUParameterBuffer. */
export function getGPUGlobalKrigingParameterValues(
  {covariance, mean = 0}: {covariance: GPUGlobalKrigingCovariance; mean?: number},
  id: string = 'global-kriging'
): Float32Array {
  validateRequirement(id, covariance?.model === 'spherical', 'covariance.model must be spherical');
  const {range, sill, nugget = 0} = covariance;
  validateFiniteNumber(id, 'covariance.range', range, MINIMUM_RANGE, MAXIMUM_RANGE);
  validateFiniteNumber(id, 'covariance.sill', sill, 0);
  validateFiniteNumber(id, 'covariance.nugget', nugget, 0);
  validateFiniteNumber(
    id,
    'covariance.sill plus covariance.nugget',
    Math.fround(sill) + Math.fround(nugget),
    MINIMUM_VARIANCE
  );
  validateFiniteNumber(id, 'mean', mean);
  return new Float32Array([1, mean, 0, 0, 0, nugget, sill, range]);
}

function getGlobalKrigingParametersWGSL(ordinary: boolean): string {
  return /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
fn hasKrigingParameters() -> bool {
  let nugget = params[paramsOffset + 5u];
  let sill = params[paramsOffset + 6u];
  let range = params[paramsOffset + 7u];
  let variance = sill + nugget;
  return params[paramsOffset] == 1.0 && ${ordinary ? '' : 'isFiniteValue(params[paramsOffset + 1u]) &&'}
    params[paramsOffset + 4u] == 0.0 && nugget >= 0.0 && sill >= 0.0 &&
    isFiniteValue(variance) && variance >= ${getWGSLFloatLiteral(MINIMUM_VARIANCE)} &&
    isFiniteValue(range) && range >= ${getWGSLFloatLiteral(MINIMUM_RANGE)} &&
    range <= ${getWGSLFloatLiteral(MAXIMUM_RANGE)};
}`;
}

export const GLOBAL_KRIGING_PARAMETERS_WGSL = getGlobalKrigingParametersWGSL(false);
export const ORDINARY_GLOBAL_KRIGING_PARAMETERS_WGSL = getGlobalKrigingParametersWGSL(true);

export const GLOBAL_KRIGING_COVARIANCE_WGSL = getPerFramePredictionCovarianceWGSL(1, 1);
