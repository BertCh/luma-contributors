// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {divideFloat64Units, getFloat64Units} from '../../../statistics/numeric';
import type {SpatialInput} from './cp-3-spatial-input';

function greatestCommonDivisor(first: bigint, second: bigint) {
  while (second !== 0n) [first, second] = [second, first % second];
  return first;
}

/** Recompute small global randomization variances as rational numbers. */
export function getExactRandomizationVariances(
  {population, included, positions, degrees, activeNeighbors}: SpatialInput,
  signal: AbortSignal
) {
  const count = BigInt(included.length);
  const neighborFactor = count - 1n;
  const countSquared = count ** 2n;
  const degreesPresent = new Set(population.map(row => degrees[row]));
  let commonDegree = 1n;
  for (const degree of degreesPresent) {
    signal.throwIfAborted();
    const divisor = BigInt(degree);
    commonDegree = (commonDegree / greatestCommonDivisor(commonDegree, divisor)) * divisor;
  }
  const scaledWeights = new Map(
    [...degreesPresent].map(degree => [degree, commonDegree / BigInt(degree)])
  );
  // Packed observations are integer multiples of 2^-149, with 925 fewer bits than binary64 units.
  const units = Array.from(included, value => getFloat64Units(value) >> 925n);
  const totalUnits = units.reduce((sum, value) => sum + value, 0n);
  const incoming = new Array<bigint>(included.length).fill(0n);
  let weightSquares = 0n;
  let valueSquares = 0n;
  let valueFourths = 0n;
  for (const [position, row] of population.entries()) {
    if ((position & 1023) === 0) signal.throwIfAborted();
    const value = count * units[position] - totalUnits;
    const square = value * value;
    valueSquares += square;
    valueFourths += square * square;
    const weight = scaledWeights.get(degrees[row])!;
    for (const neighbor of activeNeighbors[position]) {
      incoming[positions[neighbor]] += weight;
      if (row < neighbor) {
        weightSquares += (weight + scaledWeights.get(degrees[neighbor])!) ** 2n;
      }
    }
  }
  const degreeSquares = incoming.reduce((sum, weight) => sum + (commonDegree + weight) ** 2n, 0n);

  // Both S1/S0² and S2/S0² share a denominator. The common observation unit and the
  // scale from centering cancel from kurtosis.
  const weightDenominator = (commonDegree * count) ** 2n;
  const kurtosisNumerator = count * valueFourths;
  const kurtosisDenominator = valueSquares ** 2n;
  const sharedDenominator = weightDenominator * kurtosisDenominator;
  const sampleFactor = (count - 2n) * (count - 3n);
  const pairFactor = countSquared - 3n * count + 3n;

  const moranWeightTerm =
    count * (pairFactor * weightSquares - count * degreeSquares + 3n * weightDenominator);
  const moranKurtosisTerm =
    count * neighborFactor * weightSquares - 2n * count * degreeSquares + 6n * weightDenominator;
  const moranNumerator =
    (moranWeightTerm * kurtosisDenominator - moranKurtosisTerm * kurtosisNumerator) *
      neighborFactor -
    sharedDenominator * sampleFactor;
  const moranDenominator = sharedDenominator * neighborFactor ** 2n * sampleFactor;

  const gearyPairTerm =
    neighborFactor *
    weightSquares *
    (pairFactor * kurtosisDenominator - neighborFactor * kurtosisNumerator);
  const gearyDegreeTerm =
    neighborFactor *
    degreeSquares *
    ((countSquared + 3n * count - 6n) * kurtosisDenominator -
      (count * neighborFactor + 2n) * kurtosisNumerator);
  const gearyPopulationTerm =
    weightDenominator *
    ((countSquared - 3n) * kurtosisDenominator - neighborFactor ** 2n * kurtosisNumerator);
  const gearyNumerator = 4n * (gearyPairTerm + gearyPopulationTerm) - gearyDegreeTerm;
  const gearyDenominator = 4n * sharedDenominator * count * sampleFactor;
  return {
    moran: divideFloat64Units(moranNumerator << 1074n, moranDenominator),
    geary: divideFloat64Units(gearyNumerator << 1074n, gearyDenominator)
  };
}
