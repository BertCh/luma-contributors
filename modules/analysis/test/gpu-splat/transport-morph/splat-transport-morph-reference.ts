// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getSymmetricEigenOnCPU} from '../../../src/analysis-core/kernels/symmetric-eigen';
import {getSplatCovarianceValues} from '../../../src/splat-analysis/operations/splat-covariance-wgsl';

type Vector3 = readonly [number, number, number];
type Vector4 = readonly [number, number, number, number];

export type ReferenceSplat = {
  position: Vector3;
  scale: Vector3;
  rotation: Vector4;
  opacity: number;
  color: Vector4;
  mask: number;
};

export function splat(position: Vector3, overrides: Partial<ReferenceSplat> = {}): ReferenceSplat {
  return {
    position,
    scale: [1, 1, 1],
    rotation: [1, 0, 0, 0],
    opacity: 1,
    color: [1, 0, 0, 1],
    mask: 1,
    ...overrides
  };
}

const IDENTITY = [1, 0, 0, 0, 1, 0, 0, 0, 1];

function multiply(left: readonly number[], right: readonly number[]) {
  return Array.from({length: 9}, (_, index) => {
    const row = Math.floor(index / 3);
    const column = index % 3;
    return (
      left[3 * row] * right[column] +
      left[3 * row + 1] * right[3 + column] +
      left[3 * row + 2] * right[6 + column]
    );
  });
}

function symmetricPower(matrix: readonly number[], power: number) {
  const {values, vectors} = getSymmetricEigenOnCPU(Float64Array.from(matrix), 3);
  const weights = values.map(value => value ** power);
  return Array.from({length: 9}, (_, index) => {
    const row = Math.floor(index / 3);
    const column = index % 3;
    return weights.reduce(
      (sum, weight, axis) => sum + weight * vectors[row * 3 + axis] * vectors[column * 3 + axis],
      0
    );
  });
}

/**
 * Float64 oracle. Uses the symmetric positive optimal map and the trace formula, independent
 * of the GPU's alignment of nonsymmetric factors and squared factor-distance calculation.
 */
export function referencePair(
  source: ReferenceSplat,
  destination: ReferenceSplat,
  fraction: number
) {
  const covariance = getSplatCovarianceValues(source.scale, source.rotation);
  const destinationCovariance = getSplatCovarianceValues(destination.scale, destination.rotation);
  const sourceRoot = symmetricPower(covariance, 0.5);
  const sourceInverseRoot = symmetricPower(covariance, -0.5);
  const innerRoot = symmetricPower(
    multiply(multiply(sourceRoot, destinationCovariance), sourceRoot),
    0.5
  );
  const transport = multiply(multiply(sourceInverseRoot, innerRoot), sourceInverseRoot);
  const displacement = source.position.reduce(
    (sum, coordinate, axis) => sum + (coordinate - destination.position[axis]) ** 2,
    0
  );
  const trace = [0, 4, 8].reduce(
    (sum, index) => sum + covariance[index] + destinationCovariance[index] - 2 * innerRoot[index],
    0
  );
  const geodesic = IDENTITY.map(
    (entry, index) => (1 - fraction) * entry + fraction * transport[index]
  );
  return {
    cost: displacement + Math.max(0, trace),
    covariance: multiply(multiply(geodesic, covariance), geodesic),
    position: interpolate(source.position, destination.position, fraction),
    color: interpolate(source.color, destination.color, fraction)
  };
}

function interpolate(source: readonly number[], destination: readonly number[], fraction: number) {
  return source.map((value, index) => (1 - fraction) * value + fraction * destination[index]);
}

export function isEligibleSplat(row: ReferenceSplat): boolean {
  if (row.mask === 0) return false;
  const scale = row.scale.map(Math.fround);
  const rotation = row.rotation.map(Math.fround);
  const opacity = Math.fround(row.opacity);
  return (
    row.position.every(value => Math.abs(Math.fround(value)) <= 1e6) &&
    scale.every(value => value >= Math.fround(1e-6) && value <= 1e6) &&
    Math.max(...scale) <= Math.min(...scale) * 64 &&
    rotation.every(Number.isFinite) &&
    rotation.some(value => value !== 0) &&
    opacity >= 0 &&
    opacity <= 1 &&
    row.color.every(value => Math.fround(value) >= 0 && Math.fround(value) <= 1)
  );
}

function logSumExp(values: readonly number[]) {
  const shift = Math.max(...values);
  if (shift === -Infinity) return shift;
  return shift + Math.log(values.reduce((sum, value) => sum + Math.exp(value - shift), 0));
}

/** Computes the largest marginal error of the flat published layout in float64. */
export function getReferenceMarginalError(
  mass: readonly number[],
  source: readonly ReferenceSplat[],
  destination: readonly ReferenceSplat[]
) {
  const sourceEligibility = source.map(isEligibleSplat);
  const destinationEligibility = destination.map(isEligibleSplat);
  const sourceCount = sourceEligibility.filter(Boolean).length;
  const destinationCount = destinationEligibility.filter(Boolean).length;
  if (sourceCount === 0 || destinationCount === 0) return NaN;
  const sourceErrors = sourceEligibility.map((eligible, sourceRow) => {
    const begin = sourceRow * destination.length;
    const sum = mass
      .slice(begin, begin + destination.length)
      .reduce((total, value) => total + value, 0);
    return Math.abs(sum - Number(eligible) / sourceCount);
  });
  const destinationErrors = destinationEligibility.map((eligible, destinationRow) => {
    const sum = source.reduce(
      (total, _, sourceRow) => total + mass[sourceRow * destination.length + destinationRow],
      0
    );
    return Math.abs(sum - Number(eligible) / destinationCount);
  });
  return Math.max(...sourceErrors, ...destinationErrors);
}

function roundPublishedMass(value: number) {
  // Cut off subnormal probabilities before casting, even on a host that preserves them.
  return value < 2 ** -126 ? 0 : Math.fround(value);
}

/**
 * Float64 log-domain oracle with dynamic shifts inside each log-sum-exp. It leaves the cost
 * table in its original gauge, including for scaled costs at which float64 affinities underflow.
 */
export function referenceMorph(
  source: readonly ReferenceSplat[],
  destination: readonly ReferenceSplat[],
  fraction: number,
  epsilon: number,
  maximumIterations: number,
  tolerance: number
) {
  const sourceEligibility = source.map(isEligibleSplat);
  const destinationEligibility = destination.map(isEligibleSplat);
  const sourceCount = sourceEligibility.filter(Boolean).length;
  const destinationCount = destinationEligibility.filter(Boolean).length;
  const pairs = source.map((sourceRow, sourceIndex) =>
    destination.map((destinationRow, destinationIndex) =>
      sourceEligibility[sourceIndex] && destinationEligibility[destinationIndex]
        ? referencePair(sourceRow, destinationRow, fraction)
        : null
    )
  );
  const logKernel = pairs.map(row => row.map(pair => (pair ? -pair.cost / epsilon : -Infinity)));
  const canSolve =
    sourceCount > 0 &&
    destinationCount > 0 &&
    pairs.every(row => row.every(pair => pair === null || pair.cost / epsilon <= 1024));
  const sourceDual = sourceEligibility.map(eligible => (eligible ? 0 : -Infinity));
  const destinationDual = destinationEligibility.map(eligible => (eligible ? 0 : -Infinity));
  let mass = pairs.map(row =>
    row.map(pair =>
      canSolve && pair ? roundPublishedMass(1 / (sourceCount * destinationCount)) : 0
    )
  );
  let maximumMarginalError = canSolve
    ? getReferenceMarginalError(mass.flat(), source, destination)
    : NaN;
  let iterationCount = 0;
  let converged = false;
  while (canSolve && iterationCount < maximumIterations && !converged) {
    for (const [sourceRow, entries] of logKernel.entries()) {
      if (sourceEligibility[sourceRow]) {
        sourceDual[sourceRow] =
          -Math.log(sourceCount) -
          logSumExp(
            entries.map((value, destinationRow) => value + destinationDual[destinationRow])
          );
      }
    }
    for (const [destinationRow, eligible] of destinationEligibility.entries()) {
      if (eligible) {
        destinationDual[destinationRow] =
          -Math.log(destinationCount) -
          logSumExp(logKernel.map((row, sourceRow) => row[destinationRow] + sourceDual[sourceRow]));
      }
    }
    mass = logKernel.map((row, sourceRow) =>
      row.map((value, destinationRow) =>
        roundPublishedMass(
          Math.exp(value + sourceDual[sourceRow] + destinationDual[destinationRow])
        )
      )
    );
    maximumMarginalError = getReferenceMarginalError(mass.flat(), source, destination);
    iterationCount++;
    converged = maximumMarginalError <= tolerance;
  }
  const barycentricPositions = mass.flatMap(row => {
    const total = row.reduce((sum, weight) => sum + weight, 0);
    return [0, 1, 2].map(axis =>
      total > 0
        ? row.reduce(
            (sum, weight, index) =>
              weight > 0 ? sum + weight * destination[index].position[axis] : sum,
            0
          ) / total
        : NaN
    );
  });
  return {
    pairs: pairs.flat(),
    mass: mass.flat(),
    barycentricPositions,
    maximumMarginalError,
    iterationCount,
    converged
  };
}

export function coincidentAnisotropicScenes() {
  const aligned = splat([0, 0, 0], {scale: [2, 1, 1], opacity: 0.5});
  const rotated = splat([0, 0, 0], {
    scale: [2, 1, 1],
    rotation: [Math.cos(Math.PI / 8), 0, 0, Math.sin(Math.PI / 8)],
    color: [0, 0, 1, 1],
    opacity: 0.75
  });
  return {source: [aligned, rotated], destination: [rotated, aligned]};
}

export function rectangularScenes() {
  return {
    source: [splat([0, 2, 0], {opacity: 0.5}), splat([3, 2, 0], {opacity: 0.75})],
    destination: [
      splat([0, 2, 0], {color: [0, 0, 1, 1]}),
      splat([1, 2, 0], {color: [0, 1, 0, 1], opacity: 0.5}),
      splat([3, 2, 0], {color: [1, 1, 1, 1], opacity: 0.25})
    ]
  };
}
