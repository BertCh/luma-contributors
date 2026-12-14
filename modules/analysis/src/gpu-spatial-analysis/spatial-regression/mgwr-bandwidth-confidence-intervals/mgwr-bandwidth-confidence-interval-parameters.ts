// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {validateRequirement} from '../../../analysis-core/kernels/gpu-contributor-utils';

/** Caller-owned interval destinations, one row per design column, intercept first. */
export type GPUMGWRBandwidthConfidenceIntervalOutput = {
  /** Lower and upper bounds in the fitted distance units. Both are NaN when validity is zero. */
  bounds: GraphDataView<'float32x2'>;
  /** One for a usable interval from the last sweep, including a finite budget exit. */
  validity: GraphDataView<'uint32'>;
};

/** Optional Akaike-weight interval configuration for MGWR AICc bandwidth selection. */
export type GPUMGWRBandwidthConfidenceInterval = {
  /** One per-frame float32 confidence level in (0, 1]. Omit to use 0.95. */
  parameters?: GraphDataView<'float32'>;
  output: GPUMGWRBandwidthConfidenceIntervalOutput;
};

/** @internal Shared default, encoded at the same precision as a supplied parameters view. */
export const DEFAULT_MGWR_BANDWIDTH_CONFIDENCE_LEVEL = Math.fround(0.95);

/** @internal Require scores on the AICc scale before requesting an interval. */
export function validateMGWRBandwidthConfidenceIntervalSelection(
  id: string,
  hasCandidates: boolean,
  criterion: 'AICc' | 'leave-one-out' | undefined
): void {
  validateRequirement(
    id,
    hasCandidates && criterion === 'AICc',
    'bandwidthConfidenceInterval requires bandwidthCandidates and bandwidthSelection.criterion AICc'
  );
}

/** Pack one MGWR bandwidth confidence level for the optional parameters view. */
export function getGPUMGWRBandwidthConfidenceIntervalParameterValues(
  confidenceLevel = DEFAULT_MGWR_BANDWIDTH_CONFIDENCE_LEVEL
): Float32Array {
  validateRequirement(
    'multiscale-geographically-weighted-regression',
    typeof confidenceLevel === 'number' && Math.fround(confidenceLevel) > 0 && confidenceLevel <= 1,
    'bandwidthConfidenceInterval confidenceLevel must be finite in (0, 1] and positive in float32'
  );
  return Float32Array.of(confidenceLevel);
}
