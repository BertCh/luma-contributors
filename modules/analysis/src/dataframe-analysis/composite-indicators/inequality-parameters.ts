// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import {validateRequirement} from '../../analysis-core/kernels/analysis-validation-error';
import {getStorageBindingElementLimit} from '../../analysis-core/kernels/gpu-contributor-utils';

/** Number of float32 elements in a `GPUInequality` parameter view. */
export const GPU_INEQUALITY_PARAMETER_LENGTH = 4;

/** Default Palma numerator: the richest 10% of the population. */
export const GPU_INEQUALITY_DEFAULT_PALMA_TOP_SHARE = 0.1;

/** Default Palma denominator: the poorest 40% of the population. */
export const GPU_INEQUALITY_DEFAULT_PALMA_BOTTOM_SHARE = 0.4;

/**
 * Largest `zoneCount` of {@link GPUInequality} on `device`: the per-zone scratch binding with the
 * widest rows holds 44 bytes per zone in one storage binding, so 3050402 on a default device
 * (128 MiB bindings).
 */
export function getGPUInequalityMaximumZoneCount(device: Device): number {
  return getStorageBindingElementLimit(device, 44);
}

/**
 * Largest `zoneCount * lorenzKnotCount` of {@link GPUInequality} on `device`: the Lorenz knot table
 * holds one float32 per zone and knot in one storage binding, so 33554432 on a default device.
 */
export function getGPUInequalityMaximumLorenzKnotTotal(device: Device): number {
  return getStorageBindingElementLimit(device, 4);
}

/** Largest Atkinson epsilon accepted; larger values overflow `(x / mean) ^ (1 - epsilon)` in f32. */
export const GPU_INEQUALITY_MAXIMUM_EPSILON = 32;

/** Leave float32 exponent headroom for logarithmic and centered Atkinson terms. @internal */
export const ATKINSON_WEIGHT_NORMALIZATION_THRESHOLD = 2 ** 112;

/** Float32 slots of the `globalSummary` output of `GPUInequality`. */
export const GPU_INEQUALITY_GLOBAL_SUMMARY = {
  /** Theil T of all included rows pooled, computed directly from the row values. */
  TOTAL_THEIL_T: 0,
  /** Between-zone term `sum_g s_g ln(s_g / p_g)` of the Theil T decomposition. */
  BETWEEN_THEIL_T: 1,
  /** Within-zone term `sum_g s_g T_g` of the Theil T decomposition. */
  WITHIN_THEIL_T: 2,
  /** Gini coefficient of all included rows pooled. */
  GINI: 3,
  /** Number of included rows, as a float. */
  COUNT: 4,
  /** Weighted mean of all included rows. */
  MEAN: 5,
  /** Total weight (the row count when there are no weights). */
  TOTAL_WEIGHT: 6,
  /** Total weighted income `sum w x`. */
  TOTAL_INCOME: 7
} as const;

/** Number of float32 elements in the `globalSummary` output. */
export const GPU_INEQUALITY_GLOBAL_SUMMARY_LENGTH = 8;

/** CPU description of the per-frame parameters of `GPUInequality`. */
export type GPUInequalitySettings = {
  /**
   * Atkinson inequality aversion, `0` to {@link GPU_INEQUALITY_MAXIMUM_EPSILON}. `1` selects the
   * geometric-mean form. Defaults to 1.
   */
  epsilon?: number;
  /** Population share of the Palma numerator, in `(0, 1]`. Defaults to 0.1. */
  palmaTopShare?: number;
  /** Population share of the Palma denominator, in `(0, 1]`. Defaults to 0.4. */
  palmaBottomShare?: number;
};

/**
 * Packs `settings` into the float32 parameter layout `[epsilon, palmaTopShare, palmaBottomShare, 0]`.
 *
 * @param target Optional destination, at least {@link GPU_INEQUALITY_PARAMETER_LENGTH} long.
 * @throws If a value is outside its range before or after float32 packing, or positive epsilon
 * rounds to zero. Explicit epsilon 0 is legal. Validation leaves `target` unchanged.
 */
export function getGPUInequalityParameterValues(
  settings: GPUInequalitySettings = {},
  target: Float32Array = new Float32Array(GPU_INEQUALITY_PARAMETER_LENGTH)
): Float32Array {
  validateRequirement(
    'inequality',
    target.length >= GPU_INEQUALITY_PARAMETER_LENGTH,
    `target must hold at least ${GPU_INEQUALITY_PARAMETER_LENGTH} float32 elements`
  );
  const epsilon = settings.epsilon ?? 1;
  validateRequirement(
    'inequality',
    Number.isFinite(epsilon) && epsilon >= 0 && epsilon <= GPU_INEQUALITY_MAXIMUM_EPSILON,
    `epsilon must be in [0, ${GPU_INEQUALITY_MAXIMUM_EPSILON}]`
  );
  const packedEpsilon = Math.fround(epsilon);
  validateRequirement(
    'inequality',
    packedEpsilon >= 0 &&
      packedEpsilon <= GPU_INEQUALITY_MAXIMUM_EPSILON &&
      (epsilon === 0 || packedEpsilon > 0),
    `epsilon must stay in [0, ${GPU_INEQUALITY_MAXIMUM_EPSILON}] in float32 and remain positive when supplied as positive`
  );
  const topShare = packPalmaShare(
    'palmaTopShare',
    settings.palmaTopShare ?? GPU_INEQUALITY_DEFAULT_PALMA_TOP_SHARE
  );
  const bottomShare = packPalmaShare(
    'palmaBottomShare',
    settings.palmaBottomShare ?? GPU_INEQUALITY_DEFAULT_PALMA_BOTTOM_SHARE
  );
  target.set([packedEpsilon, topShare, bottomShare, 0]);
  return target;
}

function packPalmaShare(name: 'palmaTopShare' | 'palmaBottomShare', value: number): number {
  const packed = typeof value === 'number' ? Math.fround(value) : NaN;
  validateRequirement(
    'inequality',
    packed > 0 && packed <= 1 && value <= 1,
    `${name} must be in (0, 1] before and after float32 packing`
  );
  return packed;
}
