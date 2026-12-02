// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Options mirroring `GPURasterZonalStatisticsProps` topology and band calibration. */
export type ZonalStatisticsOracleOptions = {
  zoneCapacity: number;
  /** Defaults to 0xffffffff. */
  ignoredZone?: number;
  /** Raw nodata value compared before calibration. */
  noDataValue?: number;
  /** Optional per-cell validity flags. */
  validity?: ArrayLike<number>;
  scale?: number;
  offset?: number;
  /**
   * Optional per-cell weights (cell areas of a geographic raster). The sum, mean and sample
   * variance use these weights. Counts and extrema are unweighted.
   */
  cellWeights?: ArrayLike<number>;
};

/** Per-zone reference statistics. Empty zones follow the GPU convention (NaN mean/min/max). */
export type ZonalStatisticsOracleResult = {
  cellCount: number[];
  validCount: number[];
  sum: number[];
  mean: number[];
  minimum: number[];
  maximum: number[];
  /** Sum of the weights of valid cells (the valid count without `cellWeights`). */
  weightSum: number[];
  /** Reliability-weighted unbiased variance `sum w (v - m)^2 / (V1 - V2 / V1)`; NaN below 2 values. */
  sampleVariance: number[];
  standardDeviation: number[];
  overflow: number;
};

/** Computes per-zone statistics on the CPU with the same validity rules as the GPU contributor. */
export function computeZonalStatistics(
  zones: ArrayLike<number>,
  rawValues: ArrayLike<number>,
  options: ZonalStatisticsOracleOptions
): ZonalStatisticsOracleResult {
  const {zoneCapacity} = options;
  const ignoredZone = options.ignoredZone ?? 0xffffffff;
  const scale = options.scale ?? 1;
  const offset = options.offset ?? 0;
  const cellCount = new Array<number>(zoneCapacity).fill(0);
  const validCount = new Array<number>(zoneCapacity).fill(0);
  const sum = new Array<number>(zoneCapacity).fill(0);
  const minimum = new Array<number>(zoneCapacity).fill(Number.NaN);
  const maximum = new Array<number>(zoneCapacity).fill(Number.NaN);
  const weightSum = new Array<number>(zoneCapacity).fill(0);
  const zoneValues: {value: number; weight: number}[][] = Array.from(
    {length: zoneCapacity},
    () => []
  );
  let overflow = 0;
  for (let index = 0; index < zones.length; index++) {
    const zone = zones[index];
    if (zone === ignoredZone) {
      continue;
    }
    if (zone >= zoneCapacity) {
      overflow = 1;
      continue;
    }
    cellCount[zone]++;
    const raw = rawValues[index];
    if (options.validity && options.validity[index] === 0) {
      continue;
    }
    if (options.noDataValue !== undefined && raw === options.noDataValue) {
      continue;
    }
    const value = Math.fround(Math.fround(Math.fround(raw) * scale) + offset);
    if (!Number.isFinite(value)) {
      continue;
    }
    validCount[zone]++;
    const rawWeight = options.cellWeights ? options.cellWeights[index] : 1;
    const weight = Number.isFinite(rawWeight) && rawWeight > 0 ? rawWeight : 0;
    weightSum[zone] += weight;
    zoneValues[zone].push({value, weight});
    sum[zone] = options.cellWeights ? sum[zone] + weight * value : Math.fround(sum[zone] + value);
    minimum[zone] = Number.isNaN(minimum[zone]) ? value : Math.min(minimum[zone], value);
    maximum[zone] = Number.isNaN(maximum[zone]) ? value : Math.max(maximum[zone], value);
  }
  const mean = sum.map((sum, zone) => {
    if (!options.cellWeights) {
      return validCount[zone] ? sum / validCount[zone] : Number.NaN;
    }
    return validCount[zone] && weightSum[zone] > 0 ? sum / weightSum[zone] : Number.NaN;
  });
  // Two-pass reliability-weighted variance, numpy.cov(v, aweights=w, ddof=1).
  const sampleVariance = zoneValues.map((entries, zone) => {
    const weightSum = entries.reduce((total, entry) => total + entry.weight, 0);
    const weightSquareSum = entries.reduce((total, entry) => total + entry.weight ** 2, 0);
    const deviationSum = entries.reduce(
      (total, entry) =>
        entry.weight > 0 ? total + entry.weight * (entry.value - mean[zone]) ** 2 : total,
      0
    );
    let denominator = options.cellWeights
      ? weightSum !== 0
        ? weightSum - weightSquareSum / weightSum
        : 0
      : entries.length - 1;
    if (
      options.cellWeights &&
      weightSum > 0 &&
      Number.isFinite(weightSum) &&
      (!Number.isFinite(weightSquareSum) ||
        weightSquareSum === 0 ||
        denominator <= weightSum * 2 ** -26)
    ) {
      let precedingWeight = 0;
      denominator = 0;
      for (const {weight} of entries) {
        denominator +=
          2 * (Math.max(weight, precedingWeight) / weightSum) * Math.min(weight, precedingWeight);
        precedingWeight += weight;
      }
    }
    return entries.length >= 2 && denominator > 0 ? deviationSum / denominator : Number.NaN;
  });
  const standardDeviation = sampleVariance.map(Math.sqrt);
  return {
    cellCount,
    validCount,
    sum,
    mean,
    minimum,
    maximum,
    weightSum,
    sampleVariance,
    standardDeviation,
    overflow
  };
}

/** Output labels mapped to the independent parity fixture's serialized fields. */
export const ZONAL_PARITY_FIXTURE_COLUMNS = {
  cellCount: 'cellCounts',
  validCount: 'valueCounts',
  sum: 'sums',
  mean: 'means',
  minimum: 'minimums',
  maximum: 'maximums',
  weightSum: 'weightSums',
  sampleVariance: 'variances',
  standardDeviation: 'standardDeviations'
} as const;
