// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {RELATIVE_CONDITIONAL_VARIANCE_TOLERANCE} from '../variance-reduction-parameters';

export {
  getGPUKrigingVarianceReductionParameterValues as getGPUKrigingMutualInformationParameterValues,
  GPU_KRIGING_VARIANCE_REDUCTION_PARAMETER_LENGTH as GPU_KRIGING_MUTUAL_INFORMATION_PARAMETER_LENGTH
} from '../variance-reduction-parameters';

/** Pivots at or below this fraction of the corresponding prior variance are unresolved. */
export const MUTUAL_INFORMATION_PIVOT_TOLERANCE = RELATIVE_CONDITIONAL_VARIANCE_TOLERANCE;

/** Tolerates small negative latent residuals from float32 covariance subtraction. */
export const MUTUAL_INFORMATION_ORDER_TOLERANCE = 4 * MUTUAL_INFORMATION_PIVOT_TOLERANCE;
