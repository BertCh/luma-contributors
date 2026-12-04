// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {findBreakpointsByEnumeration, fitBFASTReferenceOnCPU} from './bfast-reference';

const MISSING_SLICE = 0xffffffff;
const SECONDS_PER_YEAR = 31_556_952;
const SECONDS_PER_QUARTER = 7_889_238n;

type StableHistoryOptions = {
  historySliceCount: number;
  minimumSegmentLength: number;
  maximumBreakCount: number;
  harmonicCount: number;
  includeTrend: boolean;
  period: number;
  bandwidth: number;
  criticalValue: number;
  ticksPerYear: number;
};

/** Exhaustive partition enumeration, pivoted binary64 fits, and direct residual windows. */
export function monitorStableHistoryByEnumeration(
  values: readonly number[],
  mask: readonly number[],
  ticks: readonly bigint[],
  options: StableHistoryOptions
) {
  const {historySliceCount, criticalValue, ticksPerYear} = options;
  const bandwidth = Math.fround(options.bandwidth);
  const validBandwidth = bandwidth > 0 && bandwidth <= 1;
  const columnCount = (options.includeTrend ? 2 : 1) + options.harmonicCount * 2;
  const isUsable = (slice: number) => Boolean(mask[slice]) && Number.isFinite(values[slice]);
  const periodTicks = Math.fround(Math.fround(options.period) * Math.fround(ticksPerYear));
  // The encoded period is dyadic. Scale by a power of two to use exact BigInt remainder.
  const multiplier = 2 ** Math.max(0, 23 - Math.floor(Math.log2(periodTicks)));
  const numerator = BigInt(periodTicks * multiplier);
  const denominator = BigInt(multiplier);
  const getTurns = (date: bigint, origin: bigint) =>
    Number(((date - origin) * denominator) % numerator) / Number(numerator);
  const selectionYears = ticks.map(tick => Number(tick - ticks[0]) / ticksPerYear);
  const breaks = findBreakpointsByEnumeration(values, mask, selectionYears, options, slice =>
    getTurns(ticks[slice], ticks[0])
  );
  const firstSlice = breaks?.at(-1) ?? ticks.findIndex((_, slice) => isUsable(slice));
  const historyStart = breaks === null ? MISSING_SLICE : firstSlice;
  const result = {
    historyStart,
    summary: [MISSING_SLICE, validBandwidth ? 3 : 4, 0],
    coefficients: new Array<number>(columnCount).fill(NaN),
    scores: [NaN, NaN],
    process: new Array<number>(values.length - historySliceCount).fill(NaN)
  };
  if (breaks === null) return result;

  const midpoint = ticks[0] + (ticks[ticks.length - 1] - ticks[0]) / 2n;
  const usableHistory = Array.from({length: historySliceCount}, (_, slice) => slice).filter(
    slice => slice >= historyStart && isUsable(slice)
  );
  const trendOrigin = ticks[historyStart];
  const trendSpan = Number(ticks[usableHistory[usableHistory.length - 1]] - trendOrigin);
  const observations = ticks.flatMap((tick, slice) => {
    if (slice < historyStart || !isUsable(slice)) return [];
    const design = options.includeTrend ? [1, Number(tick - trendOrigin) / trendSpan] : [1];
    for (let harmonic = 1; harmonic <= options.harmonicCount; harmonic++) {
      // Fit in the published seasonal basis directly, independently of the GPU's rotation.
      const angle = 2 * Math.PI * harmonic * getTurns(tick, midpoint);
      design.push(Math.cos(angle), Math.sin(angle));
    }
    return [{slice, value: values[slice], design}];
  });
  const history = observations.filter(({slice}) => slice < historySliceCount);
  if (!validBandwidth || observations.some(({value}) => Math.abs(value) > Math.fround(1e16))) {
    result.summary = [MISSING_SLICE, validBandwidth ? 5 : 4, history.length];
    return result;
  }
  result.summary = [MISSING_SLICE, 2, history.length];
  const coefficients = fitBFASTReferenceOnCPU(history);
  if (!coefficients) return result;
  const residuals = observations.map(({design, value}) =>
    design.reduce((residual, term, column) => residual - term * coefficients[column], value)
  );
  const sumSquares = residuals
    .slice(0, history.length)
    .reduce((sum, residual) => sum + residual ** 2, 0);
  const responseEnergy = history.reduce((total, {value}) => total + value ** 2, 0);
  if (!(sumSquares > (8 * Number.EPSILON) ** 2 * responseEnergy)) return result;

  const processScale = Math.sqrt((sumSquares * history.length) / (history.length - columnCount));
  const windowLength = Math.max(1, Math.floor(bandwidth * history.length));
  let firstEvent = MISSING_SLICE;
  let largestRatio = 0;
  for (let position = history.length; position < observations.length; position++) {
    const slice = observations[position].slice;
    const window = residuals.slice(position + 1 - windowLength, position + 1);
    const processValue = window.reduce((sum, residual) => sum + residual, 0) / processScale;
    const boundary =
      criticalValue * Math.sqrt(2 * Math.max(1, Math.log((position + 1) / history.length)));
    result.process[slice - historySliceCount] = processValue;
    largestRatio = Math.max(largestRatio, Math.abs(processValue) / boundary);
    if (firstEvent === MISSING_SLICE && Math.abs(processValue) > boundary) firstEvent = slice;
  }
  const ordered = residuals.slice(history.length).sort((left, right) => left - right);
  const upperMedian = Math.floor(ordered.length / 2);
  const magnitude = ordered.length
    ? (ordered[upperMedian] + ordered[Math.floor((ordered.length - 1) / 2)]) / 2
    : NaN;
  if (options.includeTrend) {
    const slopePerTick = coefficients[1] / trendSpan;
    coefficients[0] += slopePerTick * Number(midpoint - trendOrigin);
    coefficients[1] = slopePerTick * ticksPerYear;
  }
  return {
    ...result,
    coefficients,
    summary: [firstEvent, 0, history.length],
    scores: [magnitude, largestRatio]
  };
}

export function getInterceptStableHistoryFixtures() {
  const quarters = Array.from({length: 20}, (_, slice) => slice);
  const years = quarters.map(quarter => quarter / 4);
  const noise = years.slice(0, 16).map((_, slice) => (slice % 2 ? -1 : 1));
  const stable = [NaN, ...noise.slice(1), NaN, 1, -1, 1];
  const interrupted = noise.map((value, slice) => value + (slice < 8 ? -15 : 10));
  interrupted[8] = 1000;
  interrupted.push(1000, 13, 13, -30);
  const keepAll = years.map(() => 1);
  const cases = [
    {values: stable, mask: keepAll},
    {
      values: interrupted,
      mask: years.map((_, slice) => Number(slice !== 8 && slice !== 16))
    },
    {values: stable, mask: years.map((_, slice) => Number(slice < 3 || slice >= 16))},
    {values: years.map(() => 5), mask: keepAll},
    {values: stable, mask: years.map((_, slice) => Number(slice < 16))},
    {
      values: [
        ...noise.map((value, slice) => value + (slice < 4 ? 0 : slice < 8 ? 20 : -12)),
        -12,
        -12,
        -12,
        -12
      ],
      mask: keepAll
    }
  ];
  const options = {
    historySliceCount: 16,
    minimumSegmentLength: 4,
    maximumBreakCount: 2,
    harmonicCount: 0,
    includeTrend: false,
    period: 1,
    bandwidth: 0.5,
    criticalValue: 1,
    ticksPerYear: SECONDS_PER_YEAR
  };
  const ticks = quarters.map(quarter => BigInt(quarter) * SECONDS_PER_QUARTER);
  return {ticks, unit: 'second' as const, cases, options};
}

export function getSeasonalStableHistoryFixtures() {
  const quarters = Array.from({length: 20}, (_, slice) => slice + Number(slice >= 8));
  const years = quarters.map(quarter => quarter / 4);
  const regimeNoise = [1, -1, 1, -1, -1, 1, -1, 1];
  const observations = (interrupted: boolean) =>
    years.map((year, slice) => {
      const amplitude = interrupted && slice < 8 ? -8 : 14;
      const phase = quarters[slice] % 4;
      const seasonal = amplitude * [1, 0, -1, 0][phase] + 3 * [0, 1, 0, -1][phase];
      const noise = slice < 16 ? regimeNoise[slice % 8] : 0;
      const disturbance = interrupted && slice >= 16 ? [1000, -3, -3, -10][slice - 16] : 0;
      return 2 + 0.75 * year + seasonal + noise + disturbance;
    });
  const cases = [
    {values: observations(false), mask: years.map(() => 1)},
    {values: observations(true), mask: years.map((_, slice) => Number(slice !== 16))},
    {values: observations(false), mask: quarters.map(quarter => Number(quarter % 2 === 0))}
  ];
  const options = {
    historySliceCount: 16,
    minimumSegmentLength: 8,
    maximumBreakCount: 2,
    harmonicCount: 1,
    includeTrend: true,
    period: 1,
    bandwidth: 0.5,
    criticalValue: 1,
    ticksPerYear: SECONDS_PER_YEAR
  };
  const ticks = quarters.map(quarter => BigInt(quarter) * SECONDS_PER_QUARTER);
  return {ticks, unit: 'second' as const, cases, options};
}

export function getFarSeasonalFixtures(farTick = 1n << 31n) {
  const ticks = [0n, 1n, 2n, 3n, 4n, 5n, 6n, 7n, farTick, farTick + 3n];
  const ticksPerYear = SECONDS_PER_YEAR * 1000;
  const values = [2, 0, -1, 0, 0, 0, -1, 0, 1, Math.fround(2.7)];
  return {
    ticks,
    unit: 'millisecond' as const,
    cases: [{values, mask: values.map(() => 1)}],
    options: {
      historySliceCount: 8,
      minimumSegmentLength: 8,
      maximumBreakCount: 1,
      harmonicCount: 1,
      includeTrend: false,
      period: 4 / ticksPerYear,
      bandwidth: 0.25,
      criticalValue: 1,
      ticksPerYear
    }
  };
}

const TREND_OPTIONS = {
  includeTrend: true,
  harmonicCount: 0,
  minimumSegmentLength: 8,
  historySliceCount: 8,
  maximumBreakCount: 1,
  period: 1,
  bandwidth: 0.5,
  criticalValue: 1,
  ticksPerYear: SECONDS_PER_YEAR
};

export function getWideTrendFixtures() {
  const ticks = [0n, 1n, 1n << 27n, 1n << 28n];
  const cases = [
    {values: [0, 2 ** -27, 1, 4], mask: [1, 1, 1, 1]},
    {values: [0, 0.25, 1, 4], mask: [1, 1, 1, 1]}
  ];
  const options = {...TREND_OPTIONS, historySliceCount: 3, minimumSegmentLength: 3};
  return {ticks, unit: 'second' as const, cases, options};
}

export function getSecondSpacedTrendFixtures() {
  const ticks = Array.from({length: 9}, (_, slice) => BigInt(slice));
  const values = [
    ...ticks.slice(0, 8).map((tick, slice) => 2 * Number(tick) + (slice % 2 ? -1 : 1)),
    60
  ];
  return {
    ticks,
    unit: 'second' as const,
    cases: [{values, mask: values.map(() => 1)}],
    options: TREND_OPTIONS
  };
}

export function getRisingBoundaryFixtures() {
  const processScale = 4 / Math.sqrt(3);
  const values = [
    21,
    19,
    21,
    19,
    1,
    -1,
    1,
    -1,
    ...new Array<number>(11).fill(0),
    1.55 * processScale,
    2 * processScale
  ];
  return {
    ticks: values.map((_, slice) => BigInt(slice)),
    unit: 'second' as const,
    cases: [{values, mask: values.map(() => 1)}],
    options: {...TREND_OPTIONS, includeTrend: false, minimumSegmentLength: 4, bandwidth: 0.25}
  };
}

export function getResponseLimitFixtures() {
  const cases = [1, Math.fround(1e20)].map(amplitude => ({
    values: [amplitude, -amplitude, amplitude, -amplitude, Math.fround(5 * amplitude)],
    mask: [1, 1, 1, 1, 1]
  }));
  return {
    ticks: [0n, 1n, 2n, 3n, 4n],
    unit: 'second' as const,
    cases,
    options: {...TREND_OPTIONS, includeTrend: false, historySliceCount: 4, minimumSegmentLength: 4}
  };
}
