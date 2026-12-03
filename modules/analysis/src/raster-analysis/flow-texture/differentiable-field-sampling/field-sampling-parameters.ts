// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateFiniteNumber} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {validateRequirement} from '../../../analysis-core/kernels/analysis-validation-error';
import {
  resolveFlowLocalOrigin,
  resolveFlowRasterPlacement,
  type FlowRasterPlacement
} from '../flow-raster-placement';

export const DIFFERENTIABLE_FIELD_SAMPLING_ID = 'differentiable-field-sampling';
export const FLOW_PARAMETER_INVERSE_ID = 'flow-parameter-inverse';

export const GPU_DIFFERENTIABLE_FIELD_SAMPLING_PARAMETER_LENGTH = 4;
export const GPU_FLOW_PARAMETER_INVERSE_PARAMETER_LENGTH = 9;

/** Bounds the reciprocal size used by the position derivative. */
export const MINIMUM_FIELD_CELL_SIZE = Math.fround(1e-12);
/** Leaves headroom for subtracting two opposite-sign float32 field corners. */
export const MAXIMUM_FIELD_CORNER_MAGNITUDE = 2 ** 126;
/** Bounds trial displacements when multiplied by directions from the fit's numeric envelope. */
export const MAXIMUM_FLOW_PARAMETER = 1e6;
/** Keeps squared residuals, Jacobian products and their sums below float32 overflow. */
export const MAXIMUM_FLOW_FIT_COMPONENT = 1e12;
/** Keeps a nonzero vector error normal after squaring, averaging and halving. */
export const MINIMUM_NONZERO_FLOW_RESIDUAL_COMPONENT = 2 ** -50;
/** Floor on the mean squared Jacobian used as the Gauss–Newton denominator. */
export const MINIMUM_FLOW_SENSITIVITY = Math.fround(1e-24);
/** Largest possible squared norm of an accepted two-component lag Jacobian. */
export const MAXIMUM_FLOW_SENSITIVITY = Math.fround(2 * MAXIMUM_FLOW_FIT_COMPONENT ** 2);

export type GPUDifferentiableFieldSamplingSettings = {
  /** Outer-corner origin and signed cell sizes in planar units. */
  fieldPlacement: FlowRasterPlacement;
  /** Subtract this origin on the host from the placement and query positions before upload. */
  localOrigin?: readonly [number, number];
};

export type GPUFlowParameterInverseSettings = GPUDifferentiableFieldSamplingSettings & {
  /** Initial scalar advection lag, inside the closed interval. */
  initialParameter: number;
  /** Inclusive lower lag bound. */
  minimumParameter: number;
  /** Inclusive upper lag bound, strictly greater than the lower bound in float32. */
  maximumParameter: number;
  /** Absolute vector RMSE tolerance. Defaults to 1e-5. */
  lossTolerance?: number;
  /** Minimum mean squared lag sensitivity for local rank one. Defaults to 1e-12. */
  minimumSensitivity?: number;
};

function packFieldPlacement(
  id: string,
  settings: GPUDifferentiableFieldSamplingSettings
): Float32Array {
  const [originX, originY, cellWidth, cellHeight] = resolveFlowRasterPlacement(
    id,
    settings,
    'fieldPlacement'
  );
  const [localOriginX, localOriginY] = resolveFlowLocalOrigin(id, settings.localOrigin);
  validateFiniteNumber(id, 'fieldPlacement local origin x', originX - localOriginX);
  validateFiniteNumber(id, 'fieldPlacement local origin y', originY - localOriginY);
  validateFiniteNumber(
    id,
    'fieldPlacement absolute cell width',
    Math.abs(cellWidth),
    MINIMUM_FIELD_CELL_SIZE
  );
  validateFiniteNumber(
    id,
    'fieldPlacement absolute cell height',
    Math.abs(cellHeight),
    MINIMUM_FIELD_CELL_SIZE
  );
  return Float32Array.of(originX - localOriginX, originY - localOriginY, cellWidth, cellHeight);
}

/** Packs [local origin x, local origin y, signed cell width, signed cell height]. */
export function getGPUDifferentiableFieldSamplingParameterValues(
  settings: GPUDifferentiableFieldSamplingSettings
): Float32Array {
  return packFieldPlacement(DIFFERENTIABLE_FIELD_SAMPLING_ID, settings);
}

/** Packs placement followed by [initial lag, lower lag, upper lag, RMSE tolerance, rank floor]. */
export function getGPUFlowParameterInverseParameterValues(
  settings: GPUFlowParameterInverseSettings
): Float32Array {
  const id = FLOW_PARAMETER_INVERSE_ID;
  const placement = packFieldPlacement(id, settings);
  const {initialParameter, minimumParameter, maximumParameter} = settings;
  const lossTolerance = settings.lossTolerance ?? 1e-5;
  const minimumSensitivity = settings.minimumSensitivity ?? 1e-12;
  for (const [name, value] of Object.entries({
    initialParameter,
    minimumParameter,
    maximumParameter
  })) {
    validateFiniteNumber(id, name, value, -MAXIMUM_FLOW_PARAMETER, MAXIMUM_FLOW_PARAMETER);
  }
  validateRequirement(
    id,
    Math.fround(minimumParameter) < Math.fround(maximumParameter),
    'minimumParameter must be less than maximumParameter in float32'
  );
  validateRequirement(
    id,
    Math.fround(initialParameter) >= Math.fround(minimumParameter) &&
      Math.fround(initialParameter) <= Math.fround(maximumParameter),
    'initialParameter must be in [minimumParameter, maximumParameter] in float32'
  );
  validateFiniteNumber(id, 'lossTolerance', lossTolerance, 0, MAXIMUM_FLOW_FIT_COMPONENT);
  validateFiniteNumber(
    id,
    'minimumSensitivity',
    minimumSensitivity,
    MINIMUM_FLOW_SENSITIVITY,
    MAXIMUM_FLOW_SENSITIVITY
  );
  return Float32Array.of(
    ...placement,
    initialParameter,
    minimumParameter,
    maximumParameter,
    lossTolerance,
    minimumSensitivity
  );
}
