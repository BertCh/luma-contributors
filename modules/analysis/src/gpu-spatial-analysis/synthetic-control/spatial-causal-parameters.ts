// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateCapacity,
  validateFiniteNumber,
  validateMaximumCount
} from '../../analysis-core/kernels/gpu-contributor-utils';

/** Reference-tier bounds on the dense Gram fit, DiD scratch, and per-unit panel scan. */
export const SYNTHETIC_CONTROL_MAXIMUM_UNIT_COUNT = 24;
export const SPATIAL_DID_MAXIMUM_UNIT_COUNT = 256;
export const SPATIAL_CAUSAL_MAXIMUM_PERIOD_COUNT = 128;
/** Two command nodes per iteration. */
export const SYNTHETIC_CONTROL_MAXIMUM_ITERATIONS = 256;

export const GPU_SPATIAL_CAUSAL_LIMITS = Object.freeze({
  maximumSyntheticUnitCount: SYNTHETIC_CONTROL_MAXIMUM_UNIT_COUNT,
  maximumDifferenceInDifferencesUnitCount: SPATIAL_DID_MAXIMUM_UNIT_COUNT,
  maximumPeriodCount: SPATIAL_CAUSAL_MAXIMUM_PERIOD_COUNT,
  maximumIterations: SYNTHETIC_CONTROL_MAXIMUM_ITERATIONS
});

export const DEFAULT_SYNTHETIC_CONTROL_ITERATIONS = 128;
export const MINIMUM_CAUSAL_TOLERANCE = Math.fround(1e-7);
export const MAXIMUM_CAUSAL_TOLERANCE = Math.fround(1e-2);

/** Panel rows are contiguous by unit, with a common intervention boundary in ordinal time. */
export type SpatialCausalPanelOptions = {
  unitCount: number;
  periodCount: number;
  preTreatmentPeriodCount: number;
};

export type SpatialSyntheticControlOptions = SpatialCausalPanelOptions & {
  /** Row index in [0, unitCount). All other rows are eligible donors. */
  treatedUnitRow: number;
  /** Projected-gradient updates per assignment. Defaults to 128. */
  maximumIterations?: number;
};

export function validateSpatialCausalPanel(
  id: string,
  options: SpatialCausalPanelOptions,
  synthetic: boolean,
  gpu = true
): void {
  validateCapacity(
    id,
    'unitCount',
    options.unitCount,
    synthetic ? 3 : 4,
    !gpu
      ? 0xffffffff
      : synthetic
        ? GPU_SPATIAL_CAUSAL_LIMITS.maximumSyntheticUnitCount
        : GPU_SPATIAL_CAUSAL_LIMITS.maximumDifferenceInDifferencesUnitCount
  );
  validateCapacity(
    id,
    'periodCount',
    options.periodCount,
    2,
    gpu ? SPATIAL_CAUSAL_MAXIMUM_PERIOD_COUNT : 0xffffffff
  );
  validateCapacity(
    id,
    'preTreatmentPeriodCount',
    options.preTreatmentPeriodCount,
    1,
    options.periodCount - 1
  );
  validateMaximumCount(
    id,
    'unitCount * periodCount',
    options.unitCount * options.periodCount,
    0xffffffff
  );
}

export function validateSpatialSyntheticControlOptions(
  id: string,
  options: SpatialSyntheticControlOptions,
  gpu = true
): number {
  validateSpatialCausalPanel(id, options, true, gpu);
  validateCapacity(id, 'treatedUnitRow', options.treatedUnitRow, 0, options.unitCount - 1);
  const maximumIterations = options.maximumIterations ?? DEFAULT_SYNTHETIC_CONTROL_ITERATIONS;
  validateCapacity(
    id,
    'maximumIterations',
    maximumIterations,
    0,
    gpu ? SYNTHETIC_CONTROL_MAXIMUM_ITERATIONS : 0xffffffff
  );
  return maximumIterations;
}

/** Packs the maximum simplex duality gap as a fraction of the gap at uniform weights. */
export function getGPUSpatialSyntheticControlParameterValues(tolerance = 1e-6): Float32Array {
  validateFiniteNumber(
    'spatial-synthetic-control',
    'tolerance',
    tolerance,
    MINIMUM_CAUSAL_TOLERANCE,
    MAXIMUM_CAUSAL_TOLERANCE
  );
  return new Float32Array([tolerance]);
}

/** Packs the minimum RMS within-treatment-group variation as a fraction of maximum exposure. */
export function getGPUSpatialDifferenceInDifferencesParameterValues(
  relativeRankTolerance = 1e-6
): Float32Array {
  validateFiniteNumber(
    'spatial-difference-in-differences',
    'relativeRankTolerance',
    relativeRankTolerance,
    MINIMUM_CAUSAL_TOLERANCE,
    MAXIMUM_CAUSAL_TOLERANCE
  );
  return new Float32Array([relativeRankTolerance]);
}

export const SPATIAL_SYNTHETIC_CONTROL_INFERENCE = Object.freeze({
  method: 'exhaustive-placebo-in-space',
  estimand:
    'The observed unit’s post-treatment outcome minus its untreated counterfactual by period.',
  assumptions: Object.freeze([
    'No anticipation, no interference with donor units, and no simultaneous unit-specific shocks.',
    'An adequate pre-treatment fit and a stable donor combination for the untreated post-treatment path.',
    'Randomization interpretation requires exchangeable treatment assignment under the sharp null.'
  ]),
  uncertainty:
    'Inclusive rank of the observed post/pre RMSPE among all assignments. No pointwise confidence intervals.'
} as const);

export const SPATIAL_DIFFERENCE_IN_DIFFERENCES_INFERENCE = Object.freeze({
  method: 'cluster-robust-cr1',
  estimand:
    'The common direct effect of switching own treatment at fixed exposure and the common spillover effect per unit of exposure.',
  assumptions: Object.freeze([
    'A common intervention date, no anticipation, and parallel untreated and unexposed trends across treatment and exposure.',
    'Interference is captured by the supplied weights and exposure enters linearly, additively and with a common slope.',
    'The direct treatment effect is common across units and exposure levels.',
    'Treatment and exposure are separately identified. Uncertainty assumes independent clusters and adequate cluster support.'
  ]),
  uncertainty:
    'CR1 cluster-robust standard errors with unrestricted dependence within the supplied clusters.'
} as const);
