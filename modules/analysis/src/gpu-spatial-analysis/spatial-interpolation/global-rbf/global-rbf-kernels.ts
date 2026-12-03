// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWGSLFloatLiteral} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  GPU_GLOBAL_RBF_MINIMUM_EPSILON,
  GPU_GLOBAL_RBF_MINIMUM_SMOOTHING
} from './global-rbf-parameters';

export type GPUGlobalRBFKernel = 'gaussian' | 'inverse-multiquadric' | 'inverse-quadratic';

export const GLOBAL_RBF_PARAMETER_WGSL = /* wgsl */ `
fn validRBFParameters() -> bool {
  let epsilon = parameters[parametersOffset];
  let smoothing = parameters[parametersOffset + 1u];
  return isFiniteValue(epsilon) && epsilon >= ${getWGSLFloatLiteral(GPU_GLOBAL_RBF_MINIMUM_EPSILON)} &&
    isFiniteValue(smoothing) && smoothing >= ${getWGSLFloatLiteral(GPU_GLOBAL_RBF_MINIMUM_SMOOTHING)};
}`;

/** Calculates the radial basis without squaring large scaled distances for the inverse kernels. */
export function getGlobalRBFRadialWGSL(kernel: GPUGlobalRBFKernel): string {
  const evaluate =
    kernel === 'gaussian'
      ? `if (span >= 16.0) { return 0.0; }
  return exp(-dot(scaled, scaled));`
      : `if (span <= 1.0) {
    return ${kernel === 'inverse-multiquadric' ? 'inverseSqrt(1.0 + dot(scaled, scaled))' : '1.0 / (1.0 + dot(scaled, scaled))'};
  }
  let inverseSpan = 1.0 / span;
  let normalized = scaled / span;
  let denominator = inverseSpan * inverseSpan + dot(normalized, normalized);
  return ${kernel === 'inverse-multiquadric' ? 'inverseSpan * inverseSqrt(denominator)' : '(inverseSpan * inverseSpan) / denominator'};`;
  return /* wgsl */ `
fn evaluateRadial(first: vec2f, second: vec2f) -> f32 {
  let epsilon = parameters[parametersOffset];
  let difference = first - second;
  // A native difference can overflow even when its epsilon-scaled value is representable.
  let scaled = select(first * epsilon - second * epsilon, difference * epsilon,
    vec2<bool>(isFiniteValue(difference.x), isFiniteValue(difference.y)));
  if (!isFiniteValue(scaled.x) || !isFiniteValue(scaled.y)) { return 0.0; }
  let span = max(abs(scaled.x), abs(scaled.y));
  ${evaluate}
}`;
}
