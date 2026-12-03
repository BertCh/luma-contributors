// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

type Observation = {slice: number; value: number; design: number[]};

function getResidualSumSquares(interval: readonly Observation[], includeTrend: boolean): number {
  let observations = interval;
  if (includeTrend) {
    const firstYear = interval[0].design[1];
    const yearSpan = interval[interval.length - 1].design[1] - firstYear;
    if (!(yearSpan > 0)) return Infinity;
    observations = interval.map(observation => {
      const design = [...observation.design];
      design[1] = (design[1] - firstYear) / yearSpan;
      return {...observation, design};
    });
  }
  const coefficients = fitBFASTReferenceOnCPU(observations);
  if (!coefficients) return Infinity;
  return observations.reduce((total, {value, design}) => {
    const predicted = design.reduce(
      (sum, coefficient, column) => sum + coefficient * coefficients[column],
      0
    );
    return total + (value - predicted) ** 2;
  }, 0);
}

/** Solve binary64 normal equations with pivoting, independently of the shader's QR. */
export function fitBFASTReferenceOnCPU(observations: readonly Observation[]): number[] | null {
  const columnCount = observations[0].design.length;
  const augmented = Array.from({length: columnCount}, (_, row) =>
    Array.from({length: columnCount + 1}, (_, column) =>
      observations.reduce(
        (total, observation) =>
          total +
          observation.design[row] *
            (column === columnCount ? observation.value : observation.design[column]),
        0
      )
    )
  );
  const designScale = Math.max(...augmented.map((row, column) => Math.abs(row[column])));
  const pivotTolerance = 32 * Number.EPSILON * designScale;
  for (let column = 0; column < columnCount; column++) {
    let pivot = column;
    for (let row = column + 1; row < columnCount; row++) {
      if (Math.abs(augmented[row][column]) > Math.abs(augmented[pivot][column])) pivot = row;
    }
    if (Math.abs(augmented[pivot][column]) <= pivotTolerance) return null;
    [augmented[column], augmented[pivot]] = [augmented[pivot], augmented[column]];
    const divisor = augmented[column][column];
    augmented[column] = augmented[column].map(value => value / divisor);
    for (let row = 0; row < columnCount; row++) {
      if (row === column) continue;
      const factor = augmented[row][column];
      augmented[row] = augmented[row].map(
        (value, entry) => value - factor * augmented[column][entry]
      );
    }
  }
  return augmented.map(row => row[columnCount]);
}

/** Enumerate complete partitions by break combinations and rank them by binary64 Gaussian BIC. */
export function findBreakpointsByEnumeration(
  values: readonly number[],
  mask: readonly number[],
  years: readonly number[],
  options: {
    historySliceCount: number;
    minimumSegmentLength: number;
    maximumBreakCount: number;
    harmonicCount: number;
    includeTrend: boolean;
    period?: number;
  },
  getSeasonalTurns?: (slice: number) => number
): number[] | null {
  const observations: Observation[] = [];
  for (let slice = 0; slice < options.historySliceCount; slice++) {
    if (!mask[slice] || !Number.isFinite(values[slice])) continue;
    const design = options.includeTrend ? [1, years[slice]] : [1];
    for (let harmonic = 1; harmonic <= options.harmonicCount; harmonic++) {
      const angle = getSeasonalTurns
        ? 2 * Math.PI * harmonic * getSeasonalTurns(slice)
        : (2 * Math.PI * harmonic * years[slice]) / (options.period ?? 1);
      design.push(Math.cos(angle), Math.sin(angle));
    }
    observations.push({slice, value: values[slice], design});
  }
  const observationCount = observations.length;
  if (observationCount < options.minimumSegmentLength) return null;
  const columnCount = observations[0].design.length;
  let bestScore = Infinity;
  let bestBreaks: number[] | null = null;
  const visit = (end: number, remainingBreakCount: number, breaks: number[], priorCost: number) => {
    if (remainingBreakCount === 0) {
      const residualSumSquares =
        priorCost + getResidualSumSquares(observations.slice(0, end), options.includeTrend);
      const parameterCount = columnCount * (breaks.length + 1) + breaks.length + 1;
      const score =
        observationCount * Math.log(residualSumSquares / observationCount) +
        parameterCount * Math.log(observationCount);
      if (score < bestScore) {
        bestScore = score;
        bestBreaks = breaks.map(position => observations[position].slice);
      }
      return;
    }
    for (
      let split = remainingBreakCount * options.minimumSegmentLength;
      split <= end - options.minimumSegmentLength;
      split++
    ) {
      const segmentResidual = getResidualSumSquares(
        observations.slice(split, end),
        options.includeTrend
      );
      if (Number.isFinite(segmentResidual)) {
        visit(split, remainingBreakCount - 1, [split, ...breaks], priorCost + segmentResidual);
      }
    }
  };
  const feasibleBreakCount = Math.floor(observationCount / options.minimumSegmentLength) - 1;
  for (
    let breakCount = 0;
    breakCount <= Math.min(options.maximumBreakCount, feasibleBreakCount);
    breakCount++
  ) {
    visit(observationCount, breakCount, [], 0);
  }
  return bestBreaks;
}

export const MONITOR_HISTORY = [1, 1, 1, 1, -1, -1, -1, -1];
export const LEVEL_BREAK_FIXTURE = [0, 10, 16, 26].flatMap(level => [level, level, level, level]);
export const CLOSE_LEVEL_BREAK_FIXTURE = [
  0,
  0,
  0,
  0,
  1,
  1,
  1,
  1,
  ...[8, 8, 8, 9].map(steps => 1 + steps * 2 ** -23)
];
export const MONITOR_TEST_QUANTILES = [
  {criticalValue: 1, pValue: 0.2},
  {criticalValue: 2, pValue: 0.1},
  {criticalValue: 3, pValue: 0.02}
];

/**
 * The intercept-only history has mean zero. Sigma * sqrt(n) is 8 / sqrt(7),
 * so each MOSUM is a sum of two raw values divided by this scale.
 */
export function getMonitorStatisticForFixture(
  monitoring: readonly number[],
  mask: readonly number[]
): number {
  const validMonitoring = monitoring.filter(
    (value, slice) => mask[slice] !== 0 && Number.isFinite(value)
  );
  if (!validMonitoring.length) return NaN;
  const processValues = validMonitoring.map(
    (value, index) => ((value + (validMonitoring[index - 1] ?? -1)) * Math.sqrt(7)) / 8
  );
  return Math.max(
    ...processValues.map(
      (value, index) => Math.abs(value) / Math.sqrt(2 * Math.max(1, Math.log((index + 9) / 8)))
    )
  );
}

/** Invert the fixture's piecewise affine tail directly using the known knot slopes. */
export function getMonitorProbabilityForFixture(statistic: number): number {
  if (statistic < 1) return 1;
  if (statistic <= 2) return 0.3 - 0.1 * statistic;
  if (statistic <= 3) return 0.26 - 0.08 * statistic;
  return Number.isFinite(statistic) ? 0.02 : NaN;
}

/** Regenerate the full-window intercept calibration by direct quadrature of Gaussian image tails. */
export function getBrownianMaximumTail(threshold: number): number {
  const intervalCount = 4096;
  let sum = 0;
  for (let image = 0; (2 * image + 1) * threshold < 12; image++) {
    const lower = (2 * image + 1) * threshold;
    const width = (12 - lower) / intervalCount;
    const density = (position: number) =>
      Math.exp(-(position * position) / 2) / Math.sqrt(2 * Math.PI);
    let integral = density(lower) + density(12);
    for (let step = 1; step < intervalCount; step++) {
      integral += (step % 2 === 0 ? 2 : 4) * density(lower + step * width);
    }
    sum += ((image % 2 === 0 ? 1 : -1) * integral * width) / 3;
  }
  return 4 * sum;
}
