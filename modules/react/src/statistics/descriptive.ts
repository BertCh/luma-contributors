// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  divideFloat64Units,
  getFloat64Units,
  getMoments,
  getQuantile,
  getSortedValues
} from './numeric';

/** Linear interpolation at (count - 1) * probability. Preserve request order and ties. */
export function getQuantiles(
  values: ArrayLike<number>,
  probabilities: readonly number[]
): number[] {
  for (const probability of probabilities) {
    if (!(probability >= 0 && probability <= 1)) {
      throw new RangeError('Quantile probabilities must be finite numbers in [0, 1]');
    }
  }
  const sorted = getSortedValues(values);
  return probabilities.map(probability => getQuantile(sorted, probability));
}

function summarizeSorted(sorted: number[]) {
  const {count, min, max, mean, standardDeviation} = getMoments(sorted);
  return {count, min, max, mean, median: getQuantile(sorted, 0.5), standardDeviation};
}

/** Population moments and median of finite observations. */
export function summarizeDistribution(values: ArrayLike<number>) {
  return summarizeSorted(getSortedValues(values));
}

export type DistributionSummary = ReturnType<typeof summarizeDistribution>;

/** Quartile positions have denominator four, so their interpolation is exact in quarter units. */
function getQuartileUnits(sorted: number[], quarter: 1 | 3) {
  if (!sorted.length) return 0n;
  const position = (sorted.length - 1) * quarter;
  const index = Math.floor(position / 4);
  const lower = getFloat64Units(sorted[index]);
  const fraction = BigInt(position % 4);
  if (fraction === 0n) return 4n * lower;
  return 4n * lower + fraction * (getFloat64Units(sorted[index + 1]) - lower);
}

/** Tukey whiskers end at observations. Tail ranges can feed inclusive filters directly. */
export function summarizeBoxPlot(values: ArrayLike<number>) {
  const sorted = getSortedValues(values);
  const summary = summarizeSorted(sorted);
  const firstQuartile = getQuantile(sorted, 0.25);
  const thirdQuartile = getQuantile(sorted, 0.75);
  const lowerQuartileUnits = getQuartileUnits(sorted, 1);
  const upperQuartileUnits = getQuartileUnits(sorted, 3);
  const rangeUnits = upperQuartileUnits - lowerQuartileUnits;
  // The margin is 3/2 times the IQR, making the fence units eighths of Number.MIN_VALUE.
  const lowerFenceUnits = 2n * lowerQuartileUnits - 3n * rangeUnits;
  const upperFenceUnits = 2n * upperQuartileUnits + 3n * rangeUnits;
  const lowerFence = divideFloat64Units(lowerFenceUnits, 8n);
  const upperFence = divideFloat64Units(upperFenceUnits, 8n);
  // For finite observations, only equality with a rounded fence needs the rounding direction.
  const excludeLowerFence =
    Number.isFinite(lowerFence) && 8n * getFloat64Units(lowerFence) < lowerFenceUnits;
  const excludeUpperFence =
    Number.isFinite(upperFence) && 8n * getFloat64Units(upperFence) > upperFenceUnits;
  let first = 0;
  let last = sorted.length - 1;
  while (sorted[first] < lowerFence || (excludeLowerFence && sorted[first] === lowerFence)) first++;
  while (sorted[last] > upperFence || (excludeUpperFence && sorted[last] === upperFence)) last--;
  return {
    ...summary,
    missingCount: values.length - summary.count,
    firstQuartile,
    thirdQuartile,
    interquartileRange: sorted.length ? divideFloat64Units(rangeUnits, 4n) : NaN,
    lowerWhisker: sorted[first] ?? NaN,
    upperWhisker: sorted[last] ?? NaN,
    lowerOutlierCount: first,
    upperOutlierCount: sorted.length - last - 1,
    lowerOutliers: first ? ([summary.min, sorted[first - 1]] as const) : null,
    upperOutliers: last < sorted.length - 1 ? ([sorted[last + 1], summary.max] as const) : null
  };
}

export type BoxPlotSummary = ReturnType<typeof summarizeBoxPlot>;

/** Row-aligned population z scores. Missing values and undefined scores stay NaN. */
export function standardizeValues(values: ArrayLike<number>): Float64Array {
  const {center, deviation} = getMoments(values);
  return Float64Array.from(values, value =>
    deviation && Number.isFinite(value) ? center(value) / deviation : NaN
  );
}

/** One-based midranks. Missing rows occupy no rank and retain their positions. */
export function rankValues(values: ArrayLike<number>): Float64Array {
  const indices: number[] = [];
  for (let index = 0; index < values.length; index++) {
    if (Number.isFinite(values[index])) indices.push(index);
  }
  indices.sort((left, right) => values[left] - values[right]);
  const ranks = new Float64Array(values.length).fill(NaN);
  let first = 0;
  while (first < indices.length) {
    let end = first + 1;
    while (end < indices.length && values[indices[end]] === values[indices[first]]) end++;
    const rank = (first + 1 + end) / 2;
    for (let offset = first; offset < end; offset++) ranks[indices[offset]] = rank;
    first = end;
  }
  return ranks;
}
