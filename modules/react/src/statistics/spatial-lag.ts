// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createSum,
  divideFloat64Units,
  getFloat64Units,
  getMomentScale,
  MINIMUM_NORMAL
} from './numeric';

/** Directed host CSR. Row i owns edges [offsets[i], offsets[i + 1]). */
export type HostSpatialWeights = Readonly<{
  offsets: ArrayLike<number>;
  neighbors: ArrayLike<number>;
  weights?: ArrayLike<number>;
}>;

/** Accumulate weights and weighted values exactly when scaling loses precision. */
function getExactWeightedMean(
  values: ArrayLike<number>,
  neighbors: ArrayLike<number>,
  weights: ArrayLike<number> | undefined,
  start: number,
  end: number
) {
  let weightSum = 0n;
  let weightedSum = 0n;
  for (let edge = start; edge < end; edge++) {
    const value = values[neighbors[edge]];
    const weight = weights?.[edge] ?? 1;
    if (!weight || !Number.isFinite(value)) continue;
    const weightUnits = getFloat64Units(weight);
    weightSum += weightUnits;
    weightedSum += weightUnits * getFloat64Units(value);
  }
  return divideFloat64Units(weightedSum, weightSum);
}

/** Row-standardized weighted mean of finite neighbors. No implicit self edges. */
export function getSpatialLag(
  values: ArrayLike<number>,
  {offsets, neighbors, weights}: HostSpatialWeights
): Float64Array {
  const count = values.length;
  if (
    offsets.length !== count + 1 ||
    offsets[0] !== 0 ||
    offsets[count] !== neighbors.length ||
    (weights !== undefined && weights.length !== neighbors.length)
  ) {
    throw new RangeError('Spatial lag requires matching offsets, neighbors and weights');
  }
  const result = new Float64Array(count).fill(NaN);
  for (let row = 0; row < count; row++) {
    const start = offsets[row];
    const end = offsets[row + 1];
    if (!Number.isInteger(end) || end < start || end > neighbors.length) {
      throw new RangeError('Spatial lag offsets must be nondecreasing integer edge positions');
    }
    let maximumWeight = 0;
    let minimum = Infinity;
    let maximum = -Infinity;
    for (let edge = start; edge < end; edge++) {
      const neighbor = neighbors[edge];
      const weight = weights === undefined ? 1 : weights[edge];
      if (!Number.isInteger(neighbor) || neighbor < 0 || neighbor >= count) {
        throw new RangeError('Spatial lag neighbors must be valid row indices');
      }
      if (!Number.isFinite(weight) || weight < 0) {
        throw new RangeError('Spatial lag weights must be finite and nonnegative');
      }
      const value = values[neighbor];
      if (!weight || !Number.isFinite(value)) continue;
      maximumWeight = Math.max(maximumWeight, weight);
      minimum = Math.min(minimum, value);
      maximum = Math.max(maximum, value);
    }
    if (!maximumWeight || !Number.isFinite(values[row])) continue;
    if (minimum === maximum) {
      result[row] = minimum;
      continue;
    }
    const scale = getMomentScale(minimum, maximum);
    const canCenter =
      (minimum > 0 && minimum * 2 >= maximum) || (maximum < 0 && maximum * 2 <= minimum);
    const origin = canCenter ? minimum : 0;
    const scaledOrigin = origin / scale;
    const weightSum = createSum();
    const weightedSum = createSum();
    let needsExactMean = false;
    for (let edge = start; edge < end; edge++) {
      const value = values[neighbors[edge]];
      const weight = weights?.[edge] ?? 1;
      if (!weight || !Number.isFinite(value)) continue;
      const scaledWeight = weight / maximumWeight;
      const product = scaledWeight * (value / scale - scaledOrigin);
      // A weight at or below half an ulp of the largest weight can affect the mean
      // even when its contribution disappears from the rounded denominator.
      if (
        scaledWeight <= Number.EPSILON / 2 ||
        (value !== origin && Math.abs(product) < MINIMUM_NORMAL)
      ) {
        needsExactMean = true;
        break;
      }
      weightSum.add(scaledWeight);
      weightedSum.add(product);
    }
    const total = weightedSum.value();
    const offset = total / weightSum.value();
    const mean =
      needsExactMean || (total !== 0 && Math.abs(offset) < MINIMUM_NORMAL)
        ? getExactWeightedMean(values, neighbors, weights, start, end)
        : (scaledOrigin + offset) * scale;
    result[row] = Math.min(maximum, Math.max(minimum, mean));
  }
  return result;
}
