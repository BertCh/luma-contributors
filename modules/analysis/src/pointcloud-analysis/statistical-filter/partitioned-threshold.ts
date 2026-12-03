// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPU_NEIGHBORHOOD_STATUS_INCOMPLETE_SUPPORT} from '../../analysis-core/contracts/neighborhoods';
import {
  validateCapacity,
  validateFiniteNumber,
  validateMaximumCount,
  validateRequirement,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';

const ID = 'gpu-pointcloud-statistical-filter';
/** Bound for distances and the uploaded threshold, which are float32. */
const MAXIMUM_DISTANCE = (2 - 2 ** -23) * 2 ** 127;
/** Largest population whose count and intermediate count sums are exact in float64. */
const MAXIMUM_VALID_COUNT = Number.MAX_SAFE_INTEGER;
const NO_THRESHOLD = -1;

/** Sufficient statistics of finite, nonnegative mean distances for the partition's owned queries. */
export type PointCloudStatisticalFilterPartitionMoments = Readonly<{
  validCount: number;
  /** Float64 mean distance. Zero for an empty summary. */
  mean: number;
  /** Float64 unnormalized sum of squared deviations from the partition mean, also called M2. */
  sumSquaredDeviations: number;
  /** Zero if support was incomplete for any owned query. */
  status: Readonly<{complete: 0 | 1}>;
}>;

export type PointCloudStatisticalFilterThreshold = Readonly<{
  /** Count of usable queries, including when some support was incomplete. */
  validCount: number;
  /** Float64 population mean. NaN for an empty or incomplete population. */
  mean: number;
  /** Float64 population standard deviation. NaN for an empty or incomplete population. */
  standardDeviation: number;
  /** Float32 threshold to broadcast. -1 for an empty or incomplete population. */
  threshold: number;
  /** One if all supplied partitions certified complete support, including an empty population. */
  status: Readonly<{complete: 0 | 1}>;
}>;

/**
 * Summarize CPU-resident float32 mean distances once per owned query. Use matching neighborhood
 * status if available. Invalid or unsupported queries are excluded and clear `status.complete`.
 * Truncated nearest-K neighborhoods participate. Negative or nonfinite means do not participate.
 */
export function summarizePointCloudStatisticalFilterPartition(
  meanDistances: Float32Array,
  neighborhoodStatus?: Uint32Array
): PointCloudStatisticalFilterPartitionMoments {
  if (neighborhoodStatus) {
    validateViewLength(ID, 'neighborhoodStatus', neighborhoodStatus, meanDistances.length);
  }
  let validCount = 0;
  let mean = 0;
  let sumSquaredDeviations = 0;
  let complete: 0 | 1 = 1;
  for (let row = 0; row < meanDistances.length; row++) {
    if (
      neighborhoodStatus &&
      (neighborhoodStatus[row] & GPU_NEIGHBORHOOD_STATUS_INCOMPLETE_SUPPORT) !== 0
    ) {
      complete = 0;
      continue;
    }
    const distance = meanDistances[row];
    if (distance < 0 || !Number.isFinite(distance)) continue;
    // Welford's centered update is the Chan merge with a singleton right-hand partition.
    validCount++;
    const difference = distance - mean;
    mean += difference / validCount;
    sumSquaredDeviations += difference * (distance - mean);
  }
  return {validCount, mean, sumSquaredDeviations, status: {complete}};
}

/**
 * Merge disjoint owned-query populations once in the supplied order, then broadcast `threshold`
 * and `status.complete` to all partitions. Halo rows may supply neighbors to owned queries.
 * Exclude them from these summaries. All distances must use the same units and support policy.
 *
 * Chan's merge computes the same central moments as pooling the rows in real arithmetic.
 * In practice the summaries and the merge use float64 and can vary with partitioning or order.
 * The multiplier is encoded as float32 as in the resident filter. The cutoff is clamped to the
 * largest finite float32 and rounded to nearest float32, ties to even, once for every consumer.
 */
export function mergePointCloudStatisticalFilterPartitions(
  partitions: readonly PointCloudStatisticalFilterPartitionMoments[],
  standardDeviations = 2
): PointCloudStatisticalFilterThreshold {
  validateFiniteNumber(ID, 'standardDeviations', standardDeviations, 0, MAXIMUM_DISTANCE);
  validateRequirement(ID, standardDeviations >= 0, 'standardDeviations must be nonnegative');
  let validCount = 0;
  let mean = 0;
  let sumSquaredDeviations = 0;
  let complete: 0 | 1 = 1;
  for (const [index, partition] of partitions.entries()) {
    const name = `partitions[${index}]`;
    const {
      validCount: partitionCount,
      mean: partitionMean,
      sumSquaredDeviations: partitionSumSquaredDeviations
    } = partition;
    validateCapacity(ID, `${name}.validCount`, partitionCount, 0, MAXIMUM_VALID_COUNT);
    const maximumMean = partitionCount === 0 ? 0 : MAXIMUM_DISTANCE;
    const maximumSumSquaredDeviations =
      partitionCount <= 1 ? 0 : partitionCount * MAXIMUM_DISTANCE ** 2;
    // These moments must remain in float64. The common finite-number validator packs float32.
    validateRequirement(
      ID,
      Number.isFinite(partitionMean) && partitionMean >= 0 && partitionMean <= maximumMean,
      `${name}.mean must be in [0, ${maximumMean}]`
    );
    validateRequirement(
      ID,
      Number.isFinite(partitionSumSquaredDeviations) &&
        partitionSumSquaredDeviations >= 0 &&
        partitionSumSquaredDeviations <= maximumSumSquaredDeviations,
      `${name}.sumSquaredDeviations must be in [0, ${maximumSumSquaredDeviations}]`
    );
    const partitionComplete = partition.status?.complete;
    validateRequirement(
      ID,
      partitionComplete === 0 || partitionComplete === 1,
      `${name}.status.complete must be an integer in [0, 1]`
    );
    if (partitionComplete === 0) complete = 0;
    if (partitionCount === 0) continue;

    const combinedCount = validCount + partitionCount;
    validateMaximumCount(ID, 'total validCount', combinedCount, MAXIMUM_VALID_COUNT);
    const difference = partitionMean - mean;
    // Translating both centered sums to the pooled mean adds the between-partition variation.
    sumSquaredDeviations +=
      partitionSumSquaredDeviations +
      difference ** 2 * (validCount * (partitionCount / combinedCount));
    // Update from the more heavily weighted mean to avoid cancellation for disparate counts.
    mean =
      validCount >= partitionCount
        ? mean + difference * (partitionCount / combinedCount)
        : partitionMean - difference * (validCount / combinedCount);
    validCount = combinedCount;
  }

  if (complete === 0 || validCount === 0) {
    return {
      validCount,
      mean: NaN,
      standardDeviation: NaN,
      threshold: NO_THRESHOLD,
      status: {complete}
    };
  }
  const standardDeviation = Math.sqrt(sumSquaredDeviations / validCount);
  const threshold = Math.fround(
    Math.min(MAXIMUM_DISTANCE, mean + Math.fround(standardDeviations) * standardDeviation)
  );
  return {validCount, mean, standardDeviation, threshold, status: {complete}};
}
