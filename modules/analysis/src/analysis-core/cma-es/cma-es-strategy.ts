// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getPhiloxOpenUnitFloat, getPhiloxUnitFloat} from '../kernels/philox-random';
import {getSymmetricEigenOnCPU} from '../kernels/symmetric-eigen';
import type {EnsembleCMAESConfiguration} from './ensemble-cma-es-parameters';
import {ENSEMBLE_SEARCH_DRAWS, getEnsembleSearchRandomWords} from './ensemble-search-random';

// Refuse to whiten directions where a float64 eigensolve has little relative precision left.
const MINIMUM_RELATIVE_EIGENVALUE = 1e-14;

/** Positive-weight CMA-ES, Hansen (2016), Appendix A, equations 38–47 and Table 1. */
export function createCMAESStrategy(configuration: EnsembleCMAESConfiguration) {
  const {initialParameters, initialStepSize, populationSize, seed} = configuration;
  const parameterCount = initialParameters.length;
  const parentCount = Math.floor(populationSize / 2);
  const weights = Float64Array.from(
    {length: parentCount},
    (_, rank) => Math.log((populationSize + 1) / 2) - Math.log(rank + 1)
  );
  const weightSum = weights.reduce((sum, weight) => sum + weight, 0);
  for (let rank = 0; rank < parentCount; rank++) weights[rank] /= weightSum;
  const effectiveMass = 1 / weights.reduce((sum, weight) => sum + weight * weight, 0);

  const stepPathRate = (effectiveMass + 2) / (parameterCount + effectiveMass + 5);
  const stepDamping =
    1 + 2 * Math.max(0, Math.sqrt((effectiveMass - 1) / (parameterCount + 1)) - 1) + stepPathRate;
  const massPerParameter = effectiveMass / parameterCount;
  const covariancePathRate = (4 + massPerParameter) / (parameterCount + 4 + 2 * massPerParameter);
  const rankOneRate = 2 / ((parameterCount + 1.3) ** 2 + effectiveMass);
  const rankMuRate = Math.min(
    1 - rankOneRate,
    (2 * (0.25 + effectiveMass + 1 / effectiveMass - 2)) /
      ((parameterCount + 2) ** 2 + effectiveMass)
  );
  const expectedNormalLength =
    Math.sqrt(parameterCount) * (1 - 1 / (4 * parameterCount) + 1 / (21 * parameterCount ** 2));

  let stepSize = initialStepSize;
  let updateCount = 0;
  const mean = initialParameters.slice();
  const covariance = new Float64Array(parameterCount ** 2);
  const stepPath = new Float64Array(parameterCount);
  const covariancePath = new Float64Array(parameterCount);
  const normal = new Float64Array(parameterCount);
  const weightedStep = new Float64Array(parameterCount);
  const eigenCoordinates = new Float64Array(parameterCount);
  const steps = new Float64Array(parameterCount * populationSize);
  const population = new Float32Array(steps.length);
  let basis: {scales: Float64Array; vectors: Float64Array} | undefined;
  for (let row = 0; row < parameterCount; row++) covariance[row * parameterCount + row] = 1;

  function sample(iterationIndex: number): Float32Array | undefined {
    if (!(stepSize > 0 && Number.isFinite(stepSize))) return undefined;
    if (!basis) {
      const {values, vectors} = getSymmetricEigenOnCPU(covariance, parameterCount);
      const smallest = Math.min(...values);
      const largest = Math.max(...values);
      if (
        !(
          smallest > 0 &&
          Number.isFinite(largest) &&
          smallest / largest >= MINIMUM_RELATIVE_EIGENVALUE
        )
      ) {
        return undefined;
      }
      basis = {scales: values.map(Math.sqrt), vectors};
    }
    const {scales, vectors} = basis;
    for (let candidate = 0; candidate < populationSize; candidate++) {
      const offset = candidate * parameterCount;
      for (let axis = 0; axis < parameterCount; axis++) {
        const [radius, angle] = getEnsembleSearchRandomWords(
          seed,
          iterationIndex,
          offset + axis,
          ENSEMBLE_SEARCH_DRAWS.covarianceSample
        );
        normal[axis] =
          scales[axis] *
          Math.sqrt(-2 * Math.log(getPhiloxOpenUnitFloat(radius))) *
          Math.cos(2 * Math.PI * getPhiloxUnitFloat(angle));
      }
      for (let row = 0; row < parameterCount; row++) {
        let step = 0;
        for (let axis = 0; axis < parameterCount; axis++) {
          step += vectors[row * parameterCount + axis] * normal[axis];
        }
        // The distribution evolves in latent float64 space. The objective sees its float32
        // projection, so tied uploaded rows can still have different adaptation steps.
        steps[offset + row] = step;
        population[offset + row] = mean[row] + stepSize * step;
      }
    }
    return population;
  }

  function update(ranked: readonly number[]): void {
    // Failed candidates are never parents. With too few, omit the whole distribution update,
    // including its path-age increment, and draw again from the same distribution.
    if (!basis || ranked.length < parentCount) return;
    weightedStep.fill(0);
    for (let rank = 0; rank < parentCount; rank++) {
      const offset = ranked[rank] * parameterCount;
      for (let row = 0; row < parameterCount; row++) {
        weightedStep[row] += weights[rank] * steps[offset + row];
      }
    }

    // If C = B D² Bᵀ, B D⁻¹ Bᵀ whitens the step in the same coordinates as the old path.
    const {scales, vectors} = basis;
    for (let axis = 0; axis < parameterCount; axis++) {
      let coordinate = 0;
      for (let row = 0; row < parameterCount; row++) {
        coordinate += vectors[row * parameterCount + axis] * weightedStep[row];
      }
      eigenCoordinates[axis] = coordinate / scales[axis];
    }
    const stepPathScale = Math.sqrt(stepPathRate * (2 - stepPathRate) * effectiveMass);
    let squaredPathLength = 0;
    for (let row = 0; row < parameterCount; row++) {
      let whitened = 0;
      for (let axis = 0; axis < parameterCount; axis++) {
        whitened += vectors[row * parameterCount + axis] * eigenCoordinates[axis];
      }
      mean[row] += stepSize * weightedStep[row];
      stepPath[row] = (1 - stepPathRate) * stepPath[row] + stepPathScale * whitened;
      squaredPathLength += stepPath[row] ** 2;
    }

    updateCount++;
    const relativePathLength = Math.sqrt(squaredPathLength) / expectedNormalLength;
    const pathNormalization = Math.sqrt(1 - (1 - stepPathRate) ** (2 * updateCount));
    const useCovariancePath =
      relativePathLength / pathNormalization < 1.4 + 2 / (parameterCount + 1);
    stepSize *= Math.exp((stepPathRate / stepDamping) * (relativePathLength - 1));
    const covariancePathVariance = covariancePathRate * (2 - covariancePathRate);
    const covariancePathScale = useCovariancePath
      ? Math.sqrt(covariancePathVariance * effectiveMass)
      : 0;
    const retainedCovariance =
      1 - rankOneRate - rankMuRate + (useCovariancePath ? 0 : rankOneRate * covariancePathVariance);
    for (let row = 0; row < parameterCount; row++) {
      covariancePath[row] =
        (1 - covariancePathRate) * covariancePath[row] + covariancePathScale * weightedStep[row];
    }
    for (let row = 0; row < parameterCount; row++) {
      for (let column = 0; column <= row; column++) {
        let rankMu = 0;
        for (let rank = 0; rank < parentCount; rank++) {
          const offset = ranked[rank] * parameterCount;
          rankMu += weights[rank] * steps[offset + row] * steps[offset + column];
        }
        const index = row * parameterCount + column;
        const value =
          retainedCovariance * covariance[index] +
          rankOneRate * covariancePath[row] * covariancePath[column] +
          rankMuRate * rankMu;
        covariance[index] = value;
        covariance[column * parameterCount + row] = value;
      }
    }
    basis = undefined;
  }

  return {sample, update};
}
