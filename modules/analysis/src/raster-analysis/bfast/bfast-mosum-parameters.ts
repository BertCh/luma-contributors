// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateCapacity,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateParameterTarget} from '../raster-band-utils';

/** Bound the per-cell scan of the supplied quantile table. */
export const MAXIMUM_BFAST_MOSUM_QUANTILE_COUNT = 32;
export const BFAST_MOSUM_CALIBRATION_HEADER_LENGTH = 2;

/** One row of two-sided asymptotic intercept-only monitoring quantiles at a fixed bandwidth and horizon. */
export type GPURasterBFASTMOSUMCalibrationSettings = {
  /** Nominal fraction of the valid history observations, in (0, 1]. */
  bandwidth: number;
  /** Planned total observations divided by valid history observations, strictly above 1. */
  monitoringHorizon: number;
  /**
   * Ascending quantiles of max |OLS-MOSUM(t)| / sqrt(2 * max(1, log(t))). Values tabulated
   * for a boundary with sqrt(max(1, log(t))) instead must first be divided by sqrt(2).
   * Each probability is the two-sided upper-tail probability of the maximum through the horizon.
   */
  quantiles: readonly {criticalValue: number; pValue: number}[];
};

/** Packs [bandwidth, horizon, (criticalValue, pValue)...] and returns only the populated prefix. */
export function getGPURasterBFASTMOSUMCalibrationValues(
  settings: GPURasterBFASTMOSUMCalibrationSettings,
  target?: Float32Array
): Float32Array {
  const id = 'raster-bfast-monitor';
  validateCapacity(
    id,
    'mosumCalibration.quantiles.length',
    settings.quantiles.length,
    2,
    MAXIMUM_BFAST_MOSUM_QUANTILE_COUNT
  );
  const bandwidth = Math.fround(settings.bandwidth);
  const monitoringHorizon = Math.fround(settings.monitoringHorizon);
  validateRequirement(
    id,
    bandwidth > 0 && bandwidth <= 1,
    'mosumCalibration.bandwidth must be float32 in (0, 1]'
  );
  validateRequirement(
    id,
    Number.isFinite(monitoringHorizon) && monitoringHorizon > 1,
    'mosumCalibration.monitoringHorizon must be finite float32 above 1'
  );
  const values = [bandwidth, monitoringHorizon];
  let previousCriticalValue = 0;
  let previousPValue = 1;
  for (const quantile of settings.quantiles) {
    const criticalValue = Math.fround(quantile.criticalValue);
    const pValue = Math.fround(quantile.pValue);
    validateRequirement(
      id,
      Number.isFinite(criticalValue) && criticalValue > previousCriticalValue,
      'mosumCalibration.quantiles criticalValue must be positive finite float32 and strictly increasing'
    );
    validateRequirement(
      id,
      pValue > 0 && pValue < previousPValue,
      'mosumCalibration.quantiles pValue must be float32 in (0, 1) and strictly decreasing'
    );
    values.push(criticalValue, pValue);
    previousCriticalValue = criticalValue;
    previousPValue = pValue;
  }
  const packed = target ?? new Float32Array(values.length);
  validateParameterTarget(id, packed, values.length);
  packed.set(values);
  return packed.length === values.length ? packed : packed.subarray(0, values.length);
}

/**
 * Asymptotic OLS-MOSUM calibration for an intercept-only model, bandwidth 1 and planned horizon 2.
 * Under the stable, homoskedastic null, the normalized process is standard Brownian motion on
 * [0, 1]. At statistic x the two-sided crossing probability is the alternating reflection
 * series 4 * sum((-1)^j * Phi(-(2*j + 1)*x), j >= 0), with Phi the standard normal CDF.
 * The knots below are original evaluations of that series for the sqrt(2 * log+) boundary.
 */
export function getGPURasterBFASTInterceptMOSUMCalibrationValues(
  target?: Float32Array
): Float32Array {
  return getGPURasterBFASTMOSUMCalibrationValues(
    {
      bandwidth: 1,
      monitoringHorizon: 2,
      quantiles: [
        {criticalValue: 1.5, pValue: 0.267215214383061},
        {criticalValue: 2, pValue: 0.091000523846366},
        {criticalValue: 2.5, pValue: 0.024838661302977}
      ]
    },
    target
  );
}
