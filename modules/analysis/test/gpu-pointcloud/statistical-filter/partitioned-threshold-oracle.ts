// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Pool query rows and use two direct passes as a reference for the Chan merge. */
export function getPooledStatisticalFilterOracle(
  partitions: readonly (readonly number[])[],
  standardDeviations: number
) {
  const population = partitions
    .flat()
    .filter(distance => Number.isFinite(distance) && distance >= 0);
  const validCount = population.length;
  const mean = population.reduce((sum, distance) => sum + distance, 0) / validCount;
  const standardDeviation = Math.sqrt(
    population.reduce((sum, distance) => sum + (distance - mean) ** 2, 0) / validCount
  );
  const maximumDistance = Float32Array.of(3.4028234663852886e38)[0];
  const cutoff = mean + Math.fround(standardDeviations) * standardDeviation;
  const threshold = validCount ? Float32Array.of(Math.min(maximumDistance, cutoff))[0] : -1;
  return {
    validCount,
    mean,
    standardDeviation,
    threshold,
    validity: partitions.map(partition =>
      partition.map(distance => Number(distance >= 0 && distance <= threshold))
    )
  };
}
