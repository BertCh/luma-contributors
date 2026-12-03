// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';

/** Keeps the equal-width segmented sort's WGSL descriptor array below 2048 entries. */
export const GPU_ROBUST_FACILITY_CHOICE_MAXIMUM_DECISION_COUNT = 2047;

/** The published segmented sort accepts up to 256 entries per segment. */
export const GPU_ROBUST_FACILITY_CHOICE_MAXIMUM_SCENARIO_COUNT = 256;

/** Keeps differences and unnormalized sums of up to 256 signed costs finite in float32. */
export const GPU_ROBUST_FACILITY_CHOICE_MAXIMUM_ABSOLUTE_COST = 2 ** 118;

/** Indices in the packed uint32 selection output. */
export const GPU_ROBUST_FACILITY_CHOICE_SELECTION = Object.freeze({
  minimaxRegret: 0,
  conditionalValueAtRisk: 1,
  expectedCost: 2
});

export const ROBUST_FACILITY_CHOICE_ID = 'robust-facility-choice';

/** Packs the replayable, one-word float32 confidence level for upper-tail cost CVaR. */
export function getGPURobustFacilityChoiceParameterValues(alpha: number): Float32Array {
  validateRequirement(
    ROBUST_FACILITY_CHOICE_ID,
    Number.isFinite(alpha) && alpha >= 0 && Math.fround(alpha) < 1,
    'alpha must be in [0, 1) and round to a float32 value below 1'
  );
  return Float32Array.of(alpha === 0 ? 0 : alpha);
}
