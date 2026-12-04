// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export type EmbeddingMixtureFixture = {
  dimensions: number;
  vectors: readonly number[];
  mask?: readonly number[];
  initialWeights: readonly number[];
  initialMeans: readonly number[];
  initialVariance: readonly number[];
  maximumIterations: number;
  regularization: number;
  tolerance: number;
};

const MISSING_LABEL = 0xffffffff;
const MINIMUM_MASS = 2 ** -24;

/** Compensated sums keep reflected observation pairs from introducing order-dependent ties. */
function sumWithCompensation(values: readonly number[]): number {
  let sum = 0;
  let correction = 0;
  for (const value of values) {
    const next = sum + value;
    correction += Math.abs(sum) >= Math.abs(value) ? sum - next + value : value - next + sum;
    sum = next;
  }
  return sum + correction;
}

/**
 * Small binary64 oracle. Exactly identical live densities use their prior odds directly.
 * For distinct densities, decisions separated by less than one binary64 log-density spacing
 * in extreme tails require an independent analytical odds check.
 */
export function computeEmbeddingMixtureReference(fixture: EmbeddingMixtureFixture) {
  const {
    vectors,
    mask,
    dimensions,
    initialWeights,
    initialMeans,
    initialVariance,
    regularization,
    tolerance,
    maximumIterations
  } = fixture;
  const rowCount = vectors.length / dimensions;
  const componentCount = initialWeights.length;
  let invalidCount = 0;
  const eligibleRows: number[] = [];
  for (let row = 0; row < rowCount; row++) {
    if (mask?.[row] === 0) continue;
    const values = vectors.slice(row * dimensions, (row + 1) * dimensions);
    if (values.every(value => Number.isFinite(value) && Math.abs(value) <= 2 ** 30)) {
      eligibleRows.push(row);
    } else {
      invalidCount++;
    }
  }
  const totalWeight = initialWeights.reduce((total, weight) => total + weight, 0);
  let weights = initialWeights.map(weight => weight / totalWeight);
  const means = [...initialMeans];
  const variance = [...initialVariance];
  const labels = new Uint32Array(rowCount).fill(MISSING_LABEL);
  const responsibilities = new Float64Array(rowCount * componentCount);
  const status = {
    validity: 0,
    invalidCount,
    emptyComponentCount: 0,
    iterationCount: 0,
    converged: 0,
    iterationLimitReached: 0
  };
  if (
    eligibleRows.length === 0 ||
    totalWeight <= 0 ||
    !initialWeights.every(weight => weight === 0 || (weight >= 2 ** -120 && weight <= 1)) ||
    !means.every(mean => Number.isFinite(mean) && Math.abs(mean) <= 2 ** 30) ||
    !variance.every(value => value >= 2 ** -32 && value <= 2 ** 63) ||
    !Number.isFinite(tolerance) ||
    tolerance < 0 ||
    !(regularization >= 2 ** -32 && regularization <= 2 ** 60)
  ) {
    return {
      labels,
      responsibilities,
      weights: weights.fill(NaN),
      means: means.fill(NaN),
      variance: variance.fill(NaN),
      logLikelihood: NaN,
      status
    };
  }
  status.validity = 1;

  const centers = Array.from({length: dimensions}, (_, dimension) => {
    let minimum = Infinity;
    let maximum = -Infinity;
    for (const row of eligibleRows) {
      const value = vectors[row * dimensions + dimension];
      minimum = Math.min(minimum, value);
      maximum = Math.max(maximum, value);
    }
    return (minimum + maximum) / 2;
  });

  function getLogDensity(row: number, component: number) {
    let density = 0;
    for (let dimension = 0; dimension < dimensions; dimension++) {
      const coefficient = component * dimensions + dimension;
      const difference = vectors[row * dimensions + dimension] - means[coefficient];
      density -=
        (Math.log(2 * Math.PI * variance[coefficient]) + difference ** 2 / variance[coefficient]) /
        2;
    }
    return density;
  }

  let previousLikelihood = NaN;
  while (true) {
    const firstLive = weights.findIndex(weight => weight > 0);
    const identicalDensities = weights.every((weight, component) => {
      if (weight === 0 || component === firstLive) return true;
      for (let dimension = 0; dimension < dimensions; dimension++) {
        const coefficient = component * dimensions + dimension;
        const firstCoefficient = firstLive * dimensions + dimension;
        if (
          means[coefficient] !== means[firstCoefficient] ||
          variance[coefficient] !== variance[firstCoefficient]
        )
          return false;
      }
      return true;
    });
    let logLikelihood = 0;
    for (const row of eligibleRows) {
      let probabilities = weights;
      if (identicalDensities) {
        labels[row] = weights.indexOf(Math.max(...weights));
        logLikelihood += getLogDensity(row, firstLive);
      } else {
        const logDensities = weights.map((weight, component) =>
          weight > 0 ? Math.log(weight) + getLogDensity(row, component) : -Infinity
        );
        const maximum = Math.max(...logDensities);
        const scaled = logDensities.map(score => Math.exp(score - maximum));
        const sum = scaled.reduce((total, probability) => total + probability, 0);
        labels[row] = logDensities.indexOf(maximum);
        logLikelihood += maximum + Math.log(sum);
        probabilities = scaled.map(probability => probability / sum);
      }
      for (const [component, probability] of probabilities.entries()) {
        responsibilities[row * componentCount + component] = probability;
      }
    }
    const mass = weights.map((_, component) =>
      sumWithCompensation(
        eligibleRows.map(row => responsibilities[row * componentCount + component])
      )
    );
    status.emptyComponentCount = mass.filter(value => value <= MINIMUM_MASS).length;
    if (
      status.iterationCount > 0 &&
      Math.abs(logLikelihood / eligibleRows.length - previousLikelihood) < tolerance
    ) {
      status.converged = 1;
    } else if (status.iterationCount === maximumIterations) {
      status.iterationLimitReached = 1;
    }
    if (status.converged || status.iterationLimitReached) {
      return {labels, responsibilities, weights, means, variance, logLikelihood, status};
    }

    previousLikelihood = logLikelihood / eligibleRows.length;
    const retained = mass.map(value => (value > MINIMUM_MASS ? value : 0));
    const retainedTotal = retained.reduce((total, value) => total + value, 0);
    weights = retained.map(value => value / retainedTotal);
    for (const [component, weight] of weights.entries()) {
      if (weight === 0) continue;
      for (let dimension = 0; dimension < dimensions; dimension++) {
        const coefficient = component * dimensions + dimension;
        // Center the weighted moments in the observed range so reflections use the same origin.
        const center = centers[dimension];
        const offset =
          sumWithCompensation(
            eligibleRows.map(
              row =>
                responsibilities[row * componentCount + component] *
                (vectors[row * dimensions + dimension] - center)
            )
          ) / mass[component];
        means[coefficient] = center + offset;
        variance[coefficient] =
          regularization +
          sumWithCompensation(
            eligibleRows.map(
              row =>
                responsibilities[row * componentCount + component] *
                (vectors[row * dimensions + dimension] - center - offset) ** 2
            )
          ) /
            mass[component];
      }
    }
    status.iterationCount++;
  }
}

/** Identical Gaussian densities cancel from the odds even at a log penalty of 2^59. */
export const IDENTICAL_FAR_TAIL_FIXTURE: EmbeddingMixtureFixture = {
  dimensions: 1,
  vectors: [2 ** 30, -(2 ** 30)],
  initialWeights: [0.25, 0.75],
  initialMeans: [0, 0],
  initialVariance: [1, 1],
  maximumIterations: 0,
  regularization: 0.125,
  tolerance: 0
};

/** Original two-dimensional observations, also used by the standalone scikit-learn oracle. */
export const OVERLAPPING_MIXTURE_FIXTURE: EmbeddingMixtureFixture = {
  dimensions: 2,
  vectors: [-1, -2, -1, 2, 0, 0, 1, -2, 1, 2, 99, -101, NaN, 3],
  mask: [3, 1, 1, 1, 1, 0, 1],
  initialWeights: [0.5, 0.5],
  initialMeans: [-1, 0, 1, 0],
  initialVariance: [1, 2, 1, 2],
  maximumIterations: 1,
  regularization: 0.125,
  tolerance: 0
};

/**
 * Closed form after one update. Each component has mass 5/2, weighted x² = 2,
 * weighted y² = 8 and weighted y = 0. Its x mean comes from the two pairs at ±1.
 */
export function getOverlappingMixtureClosedForm() {
  const fixture = OVERLAPPING_MIXTURE_FIXTURE;
  const dominant = 1 / (1 + Math.exp(-2));
  const mean = (4 * dominant - 2) / 2.5;
  const firstVariance = 4 / 5 - mean ** 2 + fixture.regularization;
  const secondVariance = 16 / 5 + fixture.regularization;
  const baseLogDensity = -Math.log(2 * Math.PI * Math.sqrt(firstVariance * secondVariance));
  const flankLogDensity =
    baseLogDensity -
    2 / secondVariance +
    Math.log(
      (Math.exp(-((1 - mean) ** 2) / (2 * firstVariance)) +
        Math.exp(-((1 + mean) ** 2) / (2 * firstVariance))) /
        2
    );
  const originLogDensity = baseLogDensity - mean ** 2 / (2 * firstVariance);
  const finalDominant = 1 / (1 + Math.exp((-2 * mean) / firstVariance));
  return {
    means: [-mean, 0, mean, 0],
    variance: [firstVariance, secondVariance, firstVariance, secondVariance],
    weights: [0.5, 0.5],
    logLikelihood: 4 * flankLogDensity + originLogDensity,
    responsibilities: [
      finalDominant,
      1 - finalDominant,
      finalDominant,
      1 - finalDominant,
      0.5,
      0.5,
      1 - finalDominant,
      finalDominant,
      1 - finalDominant,
      finalDominant,
      0,
      0,
      0,
      0
    ],
    labels: [0, 0, 0, 1, 1, MISSING_LABEL, MISSING_LABEL]
  };
}
