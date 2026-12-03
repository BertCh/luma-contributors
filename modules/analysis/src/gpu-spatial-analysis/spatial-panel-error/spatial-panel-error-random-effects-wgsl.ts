// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getDenseCholeskyWGSL} from '../../analysis-core/kernels/dense-solve-wgsl';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';

export function getPanelErrorRandomEffectsProfileWGSL(
  entityCount: number,
  periodCount: number,
  coefficientCount: number
): string {
  const rowCount = entityCount * periodCount;
  const columnCount = coefficientCount + 1;
  return /* wgsl */ `
const ENTITY_COUNT = ${entityCount}u;
const PERIOD_COUNT = ${periodCount}u;
const ROW_COUNT = ${rowCount}u;
const COEFFICIENT_COUNT = ${coefficientCount}u;
const COLUMN_COUNT = ${columnCount}u;
const RESPONSE_COLUMN = COEFFICIENT_COUNT;
const LOG_TWO_PI = 1.8378770664093453f;

${IS_FINITE_VALUE_WGSL}
${GET_NAN_WGSL}
${getDenseCholeskyWGSL(entityCount)}
${entityCount === coefficientCount ? '' : getDenseCholeskyWGSL(coefficientCount)}

struct Profile {
  usable: bool,
  likelihood: f32,
  innovationVariance: f32,
  coefficients: array<f32, ${coefficientCount}>,
  bread: array<f32, ${coefficientCount ** 2}>,
  whitenedMean: array<f32, ${entityCount * columnCount}>,
  breadValid: bool,
};

fn spatialEntry(row: u32, column: u32, scaledLambda: f32) -> f32 {
  return select(0.0, 1.0, row == column) -
    scaledLambda * denseWeights[denseWeightsOffset + row * ENTITY_COUNT + column];
}

fn columnOrigin(column: u32) -> f32 {
  return components[componentsOffset + 2u * (ROW_COUNT + ENTITY_COUNT) * COLUMN_COUNT + column];
}

fn filteredValue(row: u32, column: u32, scaledLambda: f32) -> f32 {
  let entry = componentsOffset + 2u * (row * COLUMN_COUNT + column);
  return components[entry] - scaledLambda * components[entry + 1u];
}

// The time mean and deviations are orthogonal. For a deviation, multiplying by A = I-lambda W
// whitens the spatial error. In the mean block, the same filter leaves relative covariance
// M = I + T * ratio * A A'. The unfiltered panel covariance has
// log determinant log|M| - T * log|A A'|, after excluding the innovation variance.
fn fitProfile(scaledLambda: f32, logRatio: f32, needBread: bool) -> Profile {
  var result: Profile;
  let meanScale = exp(logRatio) - 1.0;
  var spatialProduct: array<f32, ${entityCount ** 2}>;
  var meanCovariance: array<f32, ${entityCount ** 2}>;
  for (var row = 0u; row < ENTITY_COUNT; row++) {
    for (var column = 0u; column <= row; column++) {
      var product = 0.0;
      for (var entity = 0u; entity < ENTITY_COUNT; entity++) {
        product += spatialEntry(row, entity, scaledLambda) * spatialEntry(column, entity, scaledLambda);
      }
      spatialProduct[row * ENTITY_COUNT + column] = product;
      meanCovariance[row * ENTITY_COUNT + column] =
        select(0.0, 1.0, row == column) + meanScale * product;
    }
  }
  var spatialFactor = factorDenseCholesky_${entityCount}(&spatialProduct, ENTITY_COUNT, true, 0.0);
  var meanFactor = factorDenseCholesky_${entityCount}(&meanCovariance, ENTITY_COUNT, true, 0.0);
  if (spatialFactor.status != 0u || meanFactor.status != 0u) { return result; }
  let logDeterminant =
    getDenseCholeskyLogDeterminant_${entityCount}(&meanCovariance, &meanFactor) -
    f32(PERIOD_COUNT) * getDenseCholeskyLogDeterminant_${entityCount}(&spatialProduct, &spatialFactor);

  var filteredMean: array<f32, ${entityCount * columnCount}>;
  var inverseMean: array<f32, ${entityCount * columnCount}>;
  for (var column = 0u; column < COLUMN_COUNT; column++) {
    var meanColumn: array<f32, ${entityCount}>;
    for (var entity = 0u; entity < ENTITY_COUNT; entity++) {
      let value = filteredValue(ROW_COUNT + entity, column, scaledLambda);
      meanColumn[entity] = value;
      filteredMean[entity * COLUMN_COUNT + column] = value;
    }
    if (!solveDenseCholesky_${entityCount}(&meanCovariance, &meanFactor, &meanColumn)) {
      return result;
    }
    for (var entity = 0u; entity < ENTITY_COUNT; entity++) {
      inverseMean[entity * COLUMN_COUNT + column] = meanColumn[entity];
    }
  }

  var gram: array<f32, ${columnCount ** 2}>;
  for (var row = 0u; row < ROW_COUNT; row++) {
    var rowValues: array<f32, ${columnCount}>;
    for (var column = 0u; column < COLUMN_COUNT; column++) {
      rowValues[column] = filteredValue(row, column, scaledLambda);
      if (!isFiniteValue(rowValues[column])) { return result; }
    }
    for (var first = 0u; first < COLUMN_COUNT; first++) {
      for (var second = 0u; second <= first; second++) {
        gram[first * COLUMN_COUNT + second] += rowValues[first] * rowValues[second];
      }
    }
  }
  for (var first = 0u; first < COLUMN_COUNT; first++) {
    for (var second = 0u; second <= first; second++) {
      var between = 0.0;
      for (var entity = 0u; entity < ENTITY_COUNT; entity++) {
        between += filteredMean[entity * COLUMN_COUNT + first] * inverseMean[entity * COLUMN_COUNT + second];
      }
      gram[first * COLUMN_COUNT + second] += f32(PERIOD_COUNT) * between;
    }
  }

  var normal: array<f32, ${coefficientCount ** 2}>;
  var coefficients: array<f32, ${coefficientCount}>;
  for (var first = 0u; first < COEFFICIENT_COUNT; first++) {
    coefficients[first] = gram[RESPONSE_COLUMN * COLUMN_COUNT + first];
    for (var second = 0u; second <= first; second++) {
      normal[first * COEFFICIENT_COUNT + second] = gram[first * COLUMN_COUNT + second];
    }
  }
  // Reject numerically rank-deficient coefficient designs, using an equilibrated pivot ratio.
  var normalFactor = factorDenseCholesky_${coefficientCount}(&normal, COEFFICIENT_COUNT, true, 1e-6);
  if (normalFactor.status != 0u ||
      !solveDenseCholesky_${coefficientCount}(&normal, &normalFactor, &coefficients)) {
    return result;
  }

  // Recompute the residual directly. A difference of normal-equation moments loses small RSS.
  var residualSum = 0.0;
  for (var row = 0u; row < ROW_COUNT; row++) {
    var residual = filteredValue(row, RESPONSE_COLUMN, scaledLambda);
    for (var column = 0u; column < COEFFICIENT_COUNT; column++) {
      residual -= filteredValue(row, column, scaledLambda) * coefficients[column];
    }
    residualSum += residual * residual;
  }
  var meanResidual: array<f32, ${entityCount}>;
  for (var entity = 0u; entity < ENTITY_COUNT; entity++) {
    var residual = filteredMean[entity * COLUMN_COUNT + RESPONSE_COLUMN];
    for (var column = 0u; column < COEFFICIENT_COUNT; column++) {
      residual -= filteredMean[entity * COLUMN_COUNT + column] * coefficients[column];
    }
    meanResidual[entity] = residual;
  }
  var meanPrecisionResidual = meanResidual;
  if (!solveDenseCholesky_${entityCount}(&meanCovariance, &meanFactor, &meanPrecisionResidual)) {
    return result;
  }
  var betweenResidualSum = 0.0;
  for (var entity = 0u; entity < ENTITY_COUNT; entity++) {
    betweenResidualSum += meanResidual[entity] * meanPrecisionResidual[entity];
  }
  residualSum += f32(PERIOD_COUNT) * betweenResidualSum;
  let responseNorm = gram[RESPONSE_COLUMN * COLUMN_COUNT + RESPONSE_COLUMN];
  // An apparently positive RSS at the float32 solve-noise floor cannot certify a Gaussian fit.
  if (!isFiniteValue(responseNorm) || !(residualSum > 1e-12 * responseNorm) ||
      !isFiniteValue(residualSum)) { return result; }
  result.innovationVariance = residualSum / f32(ROW_COUNT);
  result.likelihood = -0.5 * (f32(ROW_COUNT) * (LOG_TWO_PI + 1.0 + log(result.innovationVariance)) + logDeterminant);
  if (!isFiniteValue(result.likelihood)) { return result; }
  result.usable = true;
  result.coefficients = coefficients;
  if (needBread) {
    var bread: array<f32, ${coefficientCount ** 2}>;
    result.breadValid = invertDenseCholesky_${coefficientCount}(&normal, &normalFactor, &bread);
    result.bread = bread;
    // Equilibration factors S M S = L L'. The forward solve applies L^-1 S,
    // which equals the inverse of the ordinary lower Cholesky factor of M.
    for (var entity = 0u; entity < ENTITY_COUNT; entity++) {
      for (var column = 0u; column < COLUMN_COUNT; column++) {
        let slot = entity * COLUMN_COUNT + column;
        var value = filteredMean[slot] * meanFactor.scale[entity];
        for (var previous = 0u; previous < entity; previous++) {
          value -= meanCovariance[entity * ENTITY_COUNT + previous] *
            result.whitenedMean[previous * COLUMN_COUNT + column];
        }
        result.whitenedMean[slot] = value / meanCovariance[entity * ENTITY_COUNT + entity];
      }
    }
  }
  return result;
}
`;
}

export function getPanelErrorClusteredCovarianceWGSL(
  axis: 'entity' | 'time',
  coefficientCount: number
): string {
  return /* wgsl */ `
fn publishClusteredCovariance(profile: Profile, scaledLambda: f32) {
  var fitted = profile;
  var covariance: array<f32, ${coefficientCount ** 2}>;
  // Transform each column by A(v_t - mean(v)) + chol(M)^-1 A mean(v).
  // Cluster products of the transformed design and residual in the resulting row order.
  for (var group = 0u; group < ${axis === 'entity' ? 'ENTITY_COUNT' : 'PERIOD_COUNT'}; group++) {
    var score: array<f32, ${coefficientCount}>;
    for (var item = 0u; item < ${axis === 'entity' ? 'PERIOD_COUNT' : 'ENTITY_COUNT'}; item++) {
      let entity = ${axis === 'entity' ? 'group' : 'item'};
      let period = ${axis === 'entity' ? 'item' : 'group'};
      let row = period * ENTITY_COUNT + entity;
      var design: array<f32, ${coefficientCount}>;
      var residual = filteredValue(row, RESPONSE_COLUMN, scaledLambda) +
        fitted.whitenedMean[entity * COLUMN_COUNT + RESPONSE_COLUMN];
      for (var column = 0u; column < COEFFICIENT_COUNT; column++) {
        design[column] = filteredValue(row, column, scaledLambda) +
          fitted.whitenedMean[entity * COLUMN_COUNT + column];
        residual -= design[column] * fitted.coefficients[column];
      }
      for (var column = 0u; column < COEFFICIENT_COUNT; column++) {
        score[column] += design[column] * residual;
      }
    }
    var influence: array<f32, ${coefficientCount}>;
    for (var first = 0u; first < COEFFICIENT_COUNT; first++) {
      for (var second = 0u; second < COEFFICIENT_COUNT; second++) {
        influence[first] += fitted.bread[first * COEFFICIENT_COUNT + second] * score[second];
      }
    }
    // Map the intercept component of the influence back to the caller's predictor origins.
    for (var column = 1u; column < COEFFICIENT_COUNT; column++) {
      influence[0] -= columnOrigin(column) * influence[column];
    }
    for (var first = 0u; first < COEFFICIENT_COUNT; first++) {
      for (var second = 0u; second < COEFFICIENT_COUNT; second++) {
        covariance[first * COEFFICIENT_COUNT + second] += influence[first] * influence[second];
      }
    }
  }
  var usable = fitted.breadValid;
  for (var slot = 0u; slot < COEFFICIENT_COUNT * COEFFICIENT_COUNT; slot++) {
    usable = usable && isFiniteValue(covariance[slot]);
  }
  covarianceValidity[covarianceValidityOffset] = u32(usable);
  for (var slot = 0u; slot < COEFFICIENT_COUNT * COEFFICIENT_COUNT; slot++) {
    covarianceOut[covarianceOutOffset + slot] = select(getNaN(), covariance[slot], usable);
  }
}
`;
}
