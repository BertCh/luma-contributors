// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

const ROWS_PER_GROUP = 25;
const LOWER_GROUP_SUCCESSES = 2;
const UPPER_GROUP_SUCCESSES = ROWS_PER_GROUP - LOWER_GROUP_SUCCESSES;
const POSITIVE_GROUP_RATE = UPPER_GROUP_SUCCESSES / ROWS_PER_GROUP;
const ROW_COUNT = 2 * ROWS_PER_GROUP;

export const PROBIT_RUNTIME_ITERATION_BUDGET = 5;
export const PROBIT_RUNTIME_TIGHT_TOLERANCE = 1e-8;

/** Named operation wiring for the same fixed-size fixture. */
export function createProbitRuntimeOperationProps() {
  return {
    id: 'named-probit-runtime',
    predictors: 'predictors',
    response: 'response',
    parameters: 'fit-settings',
    rowCount: ROW_COUNT,
    predictorCount: 1,
    maximumIterations: PROBIT_RUNTIME_ITERATION_BUDGET,
    output: {
      coefficients: 'coefficients',
      standardErrors: 'standardErrors',
      fitted: 'fitted',
      marginalEffects: 'marginalEffects',
      summary: 'summary',
      status: 'status'
    }
  };
}

/** Symmetric binomial groups at x = -1 and +1. Both groups contain both outcomes. */
export function createProbitRuntimeInput() {
  return {
    predictors: Float32Array.from({length: ROW_COUNT}, (_, row) => (row < ROWS_PER_GROUP ? -1 : 1)),
    response: Float32Array.from({length: ROW_COUNT}, (_, row) => {
      const successes = row < ROWS_PER_GROUP ? LOWER_GROUP_SUCCESSES : UPPER_GROUP_SUCCESSES;
      return row % ROWS_PER_GROUP < successes ? 1 : 0;
    })
  };
}

function getNormalDensity(value: number): number {
  return Math.exp((-value * value) / 2) / Math.sqrt(2 * Math.PI);
}

/** Integrate the Taylor series of exp(-x²/2) from 0 to value (the iterates stay in [0, 1.5]). */
function getNormalProbability(value: number): number {
  let term = value;
  let integral = term;
  for (let order = 1; order <= 16; order++) {
    term *= (-value * value) / (2 * order);
    integral += term / (2 * order + 1);
  }
  return 0.5 + integral / Math.sqrt(2 * Math.PI);
}

/**
 * For these groups the intercept stays zero, and both groups give the same score for the slope
 * after accounting for the opposite signs of x. With p = Phi(slope), the total score is
 * n(0.92 - p) phi(slope) / (p(1 - p)) and expected information is
 * n phi(slope)^2 / (p(1 - p)). Their ratio is the scalar Newton step for Phi(slope) = 0.92.
 * Starting at zero, the probability and likelihood increase at every full step of this fixture.
 */
export function solveProbitRuntimeReference(threshold: number) {
  let slope = 0;
  let iterationCount = 0;
  let converged = false;
  while (iterationCount < PROBIT_RUNTIME_ITERATION_BUDGET) {
    const direction = (POSITIVE_GROUP_RATE - getNormalProbability(slope)) / getNormalDensity(slope);
    slope += direction;
    iterationCount++;
    if (Math.abs(direction) <= threshold * (1 + Math.abs(slope))) {
      converged = true;
      break;
    }
  }
  const probability = getNormalProbability(slope);
  const density = getNormalDensity(slope);
  const logLikelihood =
    2 *
    (UPPER_GROUP_SUCCESSES * Math.log(probability) +
      LOWER_GROUP_SUCCESSES * Math.log1p(-probability));
  // The two coefficients have identical diagonal information and zero cross-information.
  const standardError = converged
    ? Math.sqrt((probability * (1 - probability)) / ROW_COUNT) / density
    : NaN;
  return {
    coefficients: [0, slope],
    standardErrors: [standardError, standardError],
    fitted: Array.from({length: ROW_COUNT}, (_, row) =>
      row < ROWS_PER_GROUP ? 1 - probability : probability
    ),
    marginalEffects: [slope * density],
    summary: [ROW_COUNT, logLikelihood, -2 * logLikelihood, iterationCount],
    status: [converged ? 0 : 3]
  };
}
