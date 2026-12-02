// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {OraclePolygonFeature} from '../spatial-join/spatial-join-oracle';

/** Row value that marks a point without a feature. */
export const NO_FEATURE = 0xffffffff;

/** Inputs of {@link computeZonalStatistics}. Values are float32-representable numbers. */
export type ZonalOracleInput = {
  /** Feature row per point; values `>= featureCount` are unassigned. */
  featureRows: number[];
  featureCount: number;
  values?: number[];
  weights?: number[];
  /** Per-feature areas used for densities. */
  areas?: number[];
};

/** Per-feature results computed in float64. */
export type ZonalOracleResult = {
  pointCount: number[];
  validCount: number[];
  sum: number[];
  /** Sum of the absolute contributions, the scale of float32 summation error. */
  absoluteSums: number[];
  weightSum: number[];
  mean: number[];
  minimum: number[];
  maximum: number[];
  densities: number[];
  /** Weight sum divided by area; NaN where the area is not positive. */
  weightedDensities: number[];
  /**
   * Unbiased variance with reliability weights, `sum w (v - m)^2 / (V1 - V2 / V1)` (unit weights
   * without `weights`, which is `ddof = 1`); NaN below two valid rows or a non-positive denominator.
   */
  variance: number[];
  /** Square root of `variances`. */
  standardDeviation: number[];
};

/** Returns whether `value` is a finite number. */
const isFiniteNumber = (value: number): boolean => Number.isFinite(value);

/** CPU reference for every statistic of `GPUZonalStatistics`, following its documented semantics. */
export function computeZonalStatistics(input: ZonalOracleInput): ZonalOracleResult {
  const {featureRows, featureCount, values, weights, areas} = input;
  const zeros = () => new Array<number>(featureCount).fill(0);
  const result: ZonalOracleResult = {
    pointCount: zeros(),
    validCount: zeros(),
    sum: zeros(),
    absoluteSums: zeros(),
    weightSum: zeros(),
    mean: new Array<number>(featureCount).fill(Number.NaN),
    minimum: new Array<number>(featureCount).fill(Number.NaN),
    maximum: new Array<number>(featureCount).fill(Number.NaN),
    densities: new Array<number>(featureCount).fill(Number.NaN),
    weightedDensities: new Array<number>(featureCount).fill(Number.NaN),
    variance: new Array<number>(featureCount).fill(Number.NaN),
    standardDeviation: new Array<number>(featureCount).fill(Number.NaN)
  };
  for (const [pointIndex, row] of featureRows.entries()) {
    if (row >= featureCount) {
      continue;
    }
    result.pointCount[row]++;
    if (!values) {
      continue;
    }
    const value = values[pointIndex];
    const weight = weights ? weights[pointIndex] : 1;
    if (!isFiniteNumber(value) || !isFiniteNumber(weight)) {
      continue;
    }
    const product = Math.fround(weight * value);
    result.validCount[row]++;
    if (isFiniteNumber(product)) {
      result.sum[row] += product;
      result.absoluteSums[row] += Math.abs(product);
    }
    if (weights) {
      result.weightSum[row] += weight;
    }
    result.minimum[row] = Number.isNaN(result.minimum[row])
      ? value
      : Math.min(result.minimum[row], value);
    result.maximum[row] = Number.isNaN(result.maximum[row])
      ? value
      : Math.max(result.maximum[row], value);
  }
  for (let row = 0; row < featureCount; row++) {
    if (weights) {
      result.mean[row] =
        result.weightSum[row] === 0 ? Number.NaN : result.sum[row] / result.weightSum[row];
    } else {
      result.mean[row] =
        result.validCount[row] === 0 ? Number.NaN : result.sum[row] / result.validCount[row];
    }
    const area = areas?.[row];
    if (area !== undefined && isFiniteNumber(area) && area > 0) {
      result.densities[row] = result.pointCount[row] / area;
      result.weightedDensities[row] = result.weightSum[row] / area;
    }
  }
  if (values) {
    // Second pass around the finished means, in float64.
    const squaredDeviations = zeros();
    const weightSquares = zeros();
    for (const [pointIndex, row] of featureRows.entries()) {
      const value = values[pointIndex];
      const weight = weights ? weights[pointIndex] : 1;
      if (row >= featureCount || !isFiniteNumber(value) || !isFiniteNumber(weight)) {
        continue;
      }
      squaredDeviations[row] += weight * (value - result.mean[row]) ** 2;
      weightSquares[row] += weight * weight;
    }
    for (let row = 0; row < featureCount; row++) {
      const totalWeight = weights ? result.weightSum[row] : result.validCount[row];
      const denominator = totalWeight === 0 ? 0 : totalWeight - weightSquares[row] / totalWeight;
      if (result.validCount[row] >= 2 && denominator > 0) {
        result.variance[row] = squaredDeviations[row] / denominator;
        result.standardDeviation[row] = Math.sqrt(result.variance[row]);
      }
    }
  }
  return result;
}

/**
 * Float64 area of a polygon feature: `|shell| - sum |holes|` per polygon, summed. Each ring is
 * measured relative to its first finite vertex; non-finite vertices are skipped.
 */
export function computePolygonFeatureArea(feature: OraclePolygonFeature): number {
  let area = 0;
  for (const polygon of feature) {
    for (const [ringIndex, ring] of polygon.entries()) {
      const finite = ring.filter(([x, y]) => isFiniteNumber(x) && isFiniteNumber(y));
      let twiceArea = 0;
      for (let index = 1; index < finite.length; index++) {
        const [originX, originY] = finite[0];
        const [previousX, previousY] = finite[index - 1];
        const [currentX, currentY] = finite[index];
        twiceArea +=
          (previousX - originX) * (currentY - originY) -
          (previousY - originY) * (currentX - originX);
      }
      const ringArea = Math.abs(twiceArea) / 2;
      area += ringIndex === 0 ? ringArea : -ringArea;
    }
  }
  return area;
}

/** `[min, max]` of `statistic` over features with positive counts and finite statistics, else `[0, 0]`. */
export function computeExtent(statistic: number[], counts: number[]): [number, number] {
  let minimum = Infinity;
  let maximum = -Infinity;
  for (const [row, value] of statistic.entries()) {
    if (counts[row] > 0 && isFiniteNumber(value)) {
      minimum = Math.min(minimum, value);
      maximum = Math.max(maximum, value);
    }
  }
  return minimum > maximum ? [0, 0] : [minimum, maximum];
}
