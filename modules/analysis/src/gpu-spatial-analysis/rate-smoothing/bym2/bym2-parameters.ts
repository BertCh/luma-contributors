// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateFiniteNumber} from '../../../analysis-core/kernels/gpu-contributor-utils';

/** Bounds the reference-tier dense Newton system to 31 unknowns. */
export const GPU_BYM2_MAXIMUM_ROW_COUNT = 16;
/** Permits spare capacity while bounding the resident CSR binding. */
export const GPU_BYM2_MAXIMUM_SLOT_COUNT = 256;
/** Bounds the number of gated Newton updates emitted into the command graph. */
export const GPU_BYM2_MAXIMUM_ITERATIONS = 64;
/** Largest consecutive integer that the float32 Poisson gradient can represent exactly. */
export const GPU_BYM2_MAXIMUM_COUNT = 16_777_216;

export const BYM2_PARAMETER_COUNT = 3;
/** Reserve 32 binary exponent bits for likelihood curvature in the float32 solve. */
export const BYM2_MINIMUM_PRECISION = 2 ** -96;
export const BYM2_MINIMUM_TOLERANCE = Math.fround(1e-6);
export const BYM2_MAXIMUM_TOLERANCE = Math.fround(1e-2);
const DEFAULT_TOLERANCE = 2e-6;

/** Fixed hyperparameters for a single conditional mode solve. */
export type GPUBYM2ConditionalModeParameters = {
  /** Fraction assigned to the scaled spatial prior, in [0, 1]. */
  mixing: number;
  /** Overall prior precision, a finite float32 of at least 2^-96. */
  precision: number;
  /** Additive-effect Newton step tolerance. Defaults to 2e-6. */
  tolerance?: number;
};

/** Pack mixing, precision and tolerance for a caller-owned float32 parameters view. */
export function getGPUBYM2ConditionalModeParameterValues(
  parameters: GPUBYM2ConditionalModeParameters,
  id = 'bym2-conditional-mode'
): Float32Array {
  const {mixing, precision, tolerance = DEFAULT_TOLERANCE} = parameters;
  validateFiniteNumber(id, 'parameters.mixing', mixing, 0, 1);
  validateFiniteNumber(id, 'parameters.precision', precision, BYM2_MINIMUM_PRECISION);
  validateFiniteNumber(
    id,
    'parameters.tolerance',
    tolerance,
    BYM2_MINIMUM_TOLERANCE,
    BYM2_MAXIMUM_TOLERANCE
  );
  return Float32Array.of(mixing, precision, tolerance);
}
