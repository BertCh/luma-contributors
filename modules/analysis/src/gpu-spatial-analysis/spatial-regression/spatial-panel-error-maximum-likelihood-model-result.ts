// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateRegressionStatusReadback} from './regression-status-readback';

import type {GPURegressionModelResult} from '../../analysis-core/contracts/model-result';
import {
  validateCapacity,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import type {GPUSpatialPanelErrorMaximumLikelihoodProps} from './gpu-spatial-panel-error-maximum-likelihood';
import {
  getGPUSpatialErrorMaximumLikelihoodModelResult,
  type GPUSpatialMaximumLikelihoodReadbackInput,
  type GPUSpatialMaximumLikelihoodModelResultOptions
} from './spatial-maximum-likelihood-model-result';

/** Fitted effects and balanced-panel shape for counting profiled intercepts. */
export type GPUSpatialPanelErrorMaximumLikelihoodModelResultOptions =
  GPUSpatialMaximumLikelihoodModelResultOptions & {
    entityCount: number;
    /** Fixed-effects mode used by the estimator, including 'unit' for its default fit. */
    effects: Exclude<GPUSpatialPanelErrorMaximumLikelihoodProps['effects'], 'random' | undefined>;
    /** Fitted period count. Supplies the count when a failed fit withholds its row count. */
    periodCount?: number;
  };

/** The intercept table row is absorbed; parameterCount includes all profiled effects. */
export type GPUSpatialPanelErrorMaximumLikelihoodModelResult = Omit<
  GPURegressionModelResult,
  'kind'
> & {
  kind: 'spatial-panel-error-maximum-likelihood';
  effects: GPUSpatialPanelErrorMaximumLikelihoodModelResultOptions['effects'];
  /** NaN when the fit withholds its row count and the effects require an unknown period count. */
  absorbedEffectCount: number;
};

/**
 * Reads fixed-effects panel-error ML, preserving the published Gaussian likelihood
 * `-NT/2 * (log(2*pi*sigma2) + 1) + T*log|I-lambda*W|` and NaN absorbed-intercept row.
 * All information criteria remain unavailable (`null`). With N entities and T periods, the
 * absorbed effect count is N for 'unit', T for 'time', or N+T-1 for 'twoWay'. `parameterCount`
 * includes the absorbed effects, predictors and lambda. Residual df = NT - parameterCount.
 * `sigmaSquaredMaximumLikelihood` (RSS/NT) scales the published standard errors; `sigmaSquared`
 * is the descriptive RSS/df form. RSS here is the spatially filtered residual sum of squares.
 * On a failed fit, an unpublished row count is preserved as NaN with the fit status. When
 * published, the row count must describe a balanced panel with at least two periods and agree
 * with any supplied `periodCount`. For failed time and two-way fits without either count,
 * `absorbedEffectCount` and `parameterCount` are NaN.
 */
export function getGPUSpatialPanelErrorMaximumLikelihoodModelResult(
  readback: GPUSpatialMaximumLikelihoodReadbackInput,
  options: GPUSpatialPanelErrorMaximumLikelihoodModelResultOptions
): GPUSpatialPanelErrorMaximumLikelihoodModelResult {
  const statusCode = validateRegressionStatusReadback(
    'getGPUSpatialPanelErrorMaximumLikelihoodModelResult',
    readback.status
  );
  const {table, summary} = readback;
  const status = new Uint32Array([statusCode]);
  const result = getGPUSpatialErrorMaximumLikelihoodModelResult({table, summary, status}, options);
  const id = 'spatial-panel-error-maximum-likelihood-reader';
  const {entityCount, effects, periodCount} = options;
  validateCapacity(id, 'entityCount', entityCount);
  validateRequirement(
    id,
    ['unit', 'time', 'twoWay'].includes(effects),
    "effects must be 'unit', 'time' or 'twoWay'"
  );
  if (periodCount !== undefined) {
    validateCapacity(id, 'periodCount', periodCount, 2);
  }
  let fittedPeriodCount = periodCount ?? NaN;
  if (statusCode === 0 || !Number.isNaN(result.rowCount)) {
    fittedPeriodCount = result.rowCount / entityCount;
    validateCapacity(id, 'rowCount / entityCount (balanced panel periods)', fittedPeriodCount, 2);
    validateRequirement(
      id,
      periodCount === undefined || periodCount === fittedPeriodCount,
      'periodCount must match the published rowCount / entityCount'
    );
  }
  const absorbedEffectCount = {
    unit: entityCount,
    time: fittedPeriodCount,
    twoWay: entityCount + fittedPeriodCount - 1
  }[effects];
  // Replace the single placeholder intercept with the rank of the fixed-effects design.
  const parameterCount = result.parameterCount - 1 + absorbedEffectCount;
  const degreesOfFreedom = result.rowCount - parameterCount;
  return {
    ...result,
    kind: 'spatial-panel-error-maximum-likelihood',
    effects,
    absorbedEffectCount,
    parameterCount,
    degreesOfFreedom,
    sigmaSquared: degreesOfFreedom > 0 ? result.residualSumOfSquares / degreesOfFreedom : NaN,
    akaikeInformationCriterion: null,
    schwarzCriterion: null,
    correctedAkaikeInformationCriterion: null
  };
}
