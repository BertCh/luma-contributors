// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {ADDITION_ROUNDING_ERROR_WGSL} from '../../../analysis-core/kernels/addition-rounding-error-wgsl';
import {MULTIPLICATION_ROUNDING_ERROR_WGSL} from '../../../analysis-core/kernels/multiplication-rounding-error-wgsl';
import {ROUNDED_DIFFERENCE_WGSL} from '../../../analysis-core/kernels/rounded-difference-wgsl';
import {
  GET_NAN_WGSL,
  IS_FINITE_VALUE_WGSL,
  IS_NAN_VALUE_WGSL
} from '../../../analysis-core/kernels/wgsl-common';
import {GPU_SPATIAL_LAG_IMPACTS_STRIDE} from '../gpu-spatial-lag-impacts';
import {GPU_SPATIAL_MAXIMUM_LIKELIHOOD_TABLE_STRIDE} from '../spatial-maximum-likelihood-parameters';

/** Evaluate the bounded polynomial only when the lag contributor admits the fit. @internal */
export function getSpatialDurbinImpactsKernel(options: {
  rowCount: number;
  maximumPower: number;
  rhoIndex: number;
  laggedCoefficientRows: readonly number[];
  hasApproximation: boolean;
}): {declarations: string; body: string} {
  const {rowCount, maximumPower, rhoIndex, laggedCoefficientRows, hasApproximation} = options;
  return {
    declarations: /* wgsl */ `
${GET_NAN_WGSL}
${IS_FINITE_VALUE_WGSL}
${IS_NAN_VALUE_WGSL}
${ADDITION_ROUNDING_ERROR_WGSL}
${MULTIPLICATION_ROUNDING_ERROR_WGSL}
${ROUNDED_DIFFERENCE_WGSL}
const TABLE_STRIDE = ${GPU_SPATIAL_MAXIMUM_LIKELIHOOD_TABLE_STRIDE}u;
const IMPACT_STRIDE = ${GPU_SPATIAL_LAG_IMPACTS_STRIDE}u;
const CANCELLATION_FRACTION = 0.125;
const LAGGED_ROWS = array<u32, ${laggedCoefficientRows.length}>(
  ${laggedCoefficientRows.map(row => `${row}u`).join(', ')});

fn getPowerMoments(power: u32) -> vec3f {
  let diagonal = powerTraces[powerTracesOffset + power - 1u];
  let total = powerSums[powerSumsOffset + power - 1u];
  return vec3f(diagonal, total - diagonal, total);
}

fn getDurbinCoefficientWords(rho: f32, beta: f32, theta: f32, roundingMask: u32) -> vec2f {
  let lagCoefficient = bitcast<f32>(bitcast<u32>(rho * beta) ^ roundingMask);
  let coefficient = getRoundedDifference(lagCoefficient, -theta, roundingMask);
  let residual = getMultiplicationRoundingError(rho, beta, lagCoefficient) +
    getAdditionRoundingError(lagCoefficient, theta, coefficient);
  return vec2f(coefficient, residual);
}

fn refineDurbinImpact(beta: f32, moment: f32, coefficient: f32, coefficientError: f32,
    roundingMask: u32, ordinary: f32) -> f32 {
  let correction = bitcast<f32>(bitcast<u32>(coefficient * moment) ^ roundingMask);
  let leading = getRoundedDifference(beta, -correction, roundingMask);
  if (!isFiniteValue(leading)) { return ordinary; }
  let publicationError = getMultiplicationRoundingError(coefficient, moment, correction) +
    getAdditionRoundingError(beta, correction, leading);
  return leading + fma(coefficientError, moment, publicationError);
}

fn getDurbinImpacts(beta: f32, theta: f32, rho: f32, infinityNormValue: f32) -> vec3f {
  let constantImpacts = vec3f(beta, 0.0, beta);
  if (infinityNormValue == 0.0) { return constantImpacts; }

  // The coefficient of W^q is (rho * beta + theta) * rho^(q - 1) for q >= 1.
  // Evaluate it without dividing by rho or subtracting the published full impacts.
  var powerCoefficient = fma(rho, beta, theta);
  // Valid nonzero norms are positive. Their run-time sign bit keeps the high words
  // rounded before the integer residual helpers read them, as in the lag impacts pass.
  let roundingMask = bitcast<u32>(infinityNormValue) & 0x80000000u;
  if (powerCoefficient == 0.0) {
    // An unfused multiply-add can round rho * beta to -theta. Recover its residual
    // before deciding whether the coefficient is zero and scaling the indirect effect.
    let coefficientWords = getDurbinCoefficientWords(rho, beta, theta, roundingMask);
    powerCoefficient = coefficientWords.x + coefficientWords.y;
  }
  if (powerCoefficient == 0.0) { return constantImpacts; }
  if (!isFiniteValue(powerCoefficient)) { return vec3f(getNaN()); }
  let scaledRho = rho * infinityNormValue;
  var moments = getPowerMoments(1u);
  if (rho != 0.0) {
    moments = getPowerMoments(${maximumPower}u);
    // At most 256 stored moments; there is no scan over weight rows or edges.
    for (var power = ${maximumPower}u; power > 1u; power--) {
      moments = moments * scaledRho + getPowerMoments(power - 1u);
    }
  }
  let meanMoments = (moments / f32(${rowCount}u)) * infinityNormValue;
  var result = fma(vec3f(powerCoefficient), meanMoments, constantImpacts);
  let cancellationThreshold = CANCELLATION_FRACTION * abs(beta);
  let refineDirect = abs(result.x) < cancellationThreshold;
  let refineTotal = abs(result.z) < cancellationThreshold;
  if (refineDirect || refineTotal) {
    let coefficientWords = getDurbinCoefficientWords(rho, beta, theta, roundingMask);
    let coefficient = coefficientWords.x;
    if (isFiniteValue(coefficient)) {
      let coefficientError = coefficientWords.y;
      if (refineDirect) {
        result.x = refineDurbinImpact(beta, meanMoments.x, coefficient, coefficientError,
          roundingMask, result.x);
      }
      if (refineTotal) {
        result.z = refineDurbinImpact(beta, meanMoments.z, coefficient, coefficientError,
          roundingMask, result.z);
      }
    }
  }
  return result;
}
`,
    body: /* wgsl */ `
  let impactBase = index * IMPACT_STRIDE;
  let ordinaryBase = ordinaryImpactsOffset + impactBase;
  let ordinary = vec3f(ordinaryImpacts[ordinaryBase], ordinaryImpacts[ordinaryBase + 1u],
    ordinaryImpacts[ordinaryBase + 2u]);
  let beta = table[tableOffset + (index + 1u) * TABLE_STRIDE];
  var theta = 0.0;
  let laggedRow = LAGGED_ROWS[index];
  if (laggedRow != 0u) { theta = table[tableOffset + laggedRow * TABLE_STRIDE]; }
  var result = vec3f(getNaN());
  // A rejected lag fit writes NaN to direct, including at the exclusive norm bound.
  let usable = !isNanValue(ordinary.x) && isFiniteValue(beta) && isFiniteValue(theta);
  if (usable) {
    result = ordinary;
    if (theta != 0.0) {
      result = getDurbinImpacts(beta, theta, table[tableOffset + ${rhoIndex}u * TABLE_STRIDE],
        infinityNorm[infinityNormOffset]);
    }
  }
  impacts[impactsOffset + impactBase] = result.x;
  impacts[impactsOffset + impactBase + 1u] = result.y;
  impacts[impactsOffset + impactBase + 2u] = result.z;
  ${hasApproximation ? 'if (index == 0u) { approximation[approximationOffset] = 1u; }' : ''}`
  };
}
