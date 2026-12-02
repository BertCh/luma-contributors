// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export type EnsembleScenario = {values: Float32Array; mask?: Uint32Array};

/** Float64 equivalent of NumPy percentile(method="linear") on an already ordered sample. */
export function getLinearPercentile(sorted: readonly number[], fraction: number): number {
  if (sorted.length === 0) return NaN;
  const rank = fraction * (sorted.length - 1);
  const lower = Math.floor(rank);
  return sorted[lower] + (rank - lower) * (sorted[Math.ceil(rank)] - sorted[lower]);
}

/** Retains all samples and recomputes two-pass float64 statistics for each cell. */
export function computeEnsembleFoldOracle(
  scenarios: readonly EnsembleScenario[],
  cellCount: number,
  range: readonly [number, number],
  binCount: number,
  thresholds: readonly number[],
  percentiles: readonly number[]
) {
  const [minimum, maximum] = range.map(Math.fround);
  const edges = Array.from({length: binCount - 1}, (_, index) =>
    Math.fround(minimum + ((index + 1) * (maximum - minimum)) / binCount)
  );
  return Array.from({length: cellCount}, (_, cell) => {
    const samples: number[] = [];
    const histogram = new Array<number>(binCount).fill(0);
    let outsideRange = false;
    for (const scenario of scenarios) {
      const value = scenario.values[cell];
      if (scenario.mask?.[cell] === 0 || !Number.isFinite(value)) continue;
      samples.push(value === 0 ? 0 : value);
      if (value < minimum || value > maximum) {
        outsideRange = true;
        continue;
      }
      const nextEdge = edges.findIndex(edge => value < edge);
      histogram[nextEdge < 0 ? binCount - 1 : nextEdge]++;
    }
    samples.sort((left, right) => left - right);
    const validCount = samples.length;
    const mean = samples.reduce((sum, value) => sum + value, 0) / validCount;
    const variance = samples.reduce((sum, value) => sum + (value - mean) ** 2, 0) / validCount;
    const exceedanceCounts = thresholds.map(
      threshold => samples.filter(value => value > threshold).length
    );
    return {
      outsideRange,
      histogram,
      exceedanceCounts,
      exceedanceProbability: exceedanceCounts.map(count =>
        validCount ? count / scenarios.length : NaN
      ),
      validCount,
      minimum: samples[0] ?? NaN,
      maximum: samples[validCount - 1] ?? NaN,
      mean,
      variance,
      standardDeviation: Math.sqrt(variance),
      percentiles: percentiles.map(fraction => getLinearPercentile(samples, fraction))
    };
  });
}
