// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createSum, divideFloat64Units, getFloat64Units} from '../../../statistics/numeric';
import type {SpatialInput} from './cp-3-spatial-input';

/** Resolve the sign of centered row sums without first rounding the population mean. */
export function createLocalCentering({included, positions, moments}: SpatialInput) {
  const populationSum = createSum();
  const populationMagnitude = createSum();
  for (const value of included) {
    populationSum.add(value);
    populationMagnitude.add(Math.abs(value));
  }
  const count = included.length;
  const total = populationSum.value();
  const magnitude = populationMagnitude.value();
  let exactTotal: bigint | undefined;

  function getCenteredContrast(
    sum: number,
    sumMagnitude: number,
    weight: number,
    divisor: number,
    getExactSum: () => bigint
  ) {
    const numerator = count * sum - weight * total;
    // Test whether rounding in the sums or products could obscure the sign. In that case
    // evaluate the same integer-weighted contrast exactly, including very small nonzero results.
    const roundingBound = 8 * Number.EPSILON * (count * sumMagnitude + weight * magnitude);
    if (Math.abs(numerator) > roundingBound) {
      return numerator / (count * divisor * moments.scale);
    }
    if (exactTotal === undefined) {
      exactTotal = 0n;
      for (const value of included) exactTotal += getFloat64Units(value);
    }
    const units = BigInt(count) * getExactSum() - BigInt(weight) * exactTotal;
    return divideFloat64Units(units, BigInt(count) * BigInt(divisor)) / moments.scale;
  }

  return {
    focus(position: number) {
      const value = included[position];
      return getCenteredContrast(value, Math.abs(value), 1, 1, () => getFloat64Units(value));
    },
    neighborhood(position: number, neighbors: readonly number[], hot: boolean) {
      const degree = neighbors.length;
      // Moran averages neighbors. Gi* adds the focal value with weight 1.
      const focalWeight = hot ? degree : 0;
      const focus = included[position];
      const rowSum = createSum();
      const rowMagnitude = createSum();
      rowSum.add(focus * focalWeight);
      rowMagnitude.add(Math.abs(focus) * focalWeight);
      for (const neighbor of neighbors) {
        const value = included[positions[neighbor]];
        rowSum.add(value);
        rowMagnitude.add(Math.abs(value));
      }
      return getCenteredContrast(
        rowSum.value(),
        rowMagnitude.value(),
        degree + focalWeight,
        degree,
        () => {
          let units = getFloat64Units(focus) * BigInt(focalWeight);
          for (const neighbor of neighbors) units += getFloat64Units(included[positions[neighbor]]);
          return units;
        }
      );
    }
  };
}
