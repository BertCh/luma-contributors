// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import type {GPUTemporalContext} from '../../../src/analysis-core/contracts/temporal-context';
import {GPURasterBFASTBreakpoints} from '../../../src/raster-analysis/bfast/gpu-raster-bfast-breakpoints';
import {
  getGPURasterBFASTInterceptMOSUMCalibrationValues,
  getGPURasterBFASTMOSUMCalibrationValues
} from '../../../src/raster-analysis/bfast/bfast-mosum-parameters';
import {
  GPURasterBFASTMonitor,
  GPU_RASTER_BFAST_MONITOR_NO_BREAK,
  getGPURasterBFASTMonitorParameterValues
} from '../../../src/raster-analysis/raster-time-series/gpu-raster-bfast-monitor';
import {createRasterTimeSeriesHarness} from '../raster-time-series/raster-time-series-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  CLOSE_LEVEL_BREAK_FIXTURE,
  LEVEL_BREAK_FIXTURE,
  MONITOR_HISTORY,
  MONITOR_TEST_QUANTILES,
  findBreakpointsByEnumeration,
  getBrownianMaximumTail,
  getMonitorProbabilityForFixture,
  getMonitorStatisticForFixture
} from './bfast-reference';

const CONTEXT: GPUTemporalContext = {
  unit: 'second',
  epoch: 0n,
  encoding: 'int64-words',
  axis: {kind: 'irregular'}
};
const SECONDS_PER_QUARTER = 7_889_238n;

it('fits multiple seasonal regimes on the history and maps compacted breaks to original slices', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createRasterTimeSeriesHarness(device);
  const historySliceCount = 24;
  const sliceCount = historySliceCount + 2;
  const period = 2;
  const years = Array.from({length: sliceCount}, (_, slice) => slice / 2 + (slice >= 12 ? 1 : 0));
  // Both future values and their dates are far from the history. Neither enters the BIC search.
  years[24] = 200;
  years[25] = 250;
  const unmasked = years.map(() => 1);
  const changedMask = unmasked.map((flag, slice) => (slice === 8 ? 0 : flag));
  const stableValues = years.map((_, slice) => (slice % 2 === 0 ? 1 : -1));
  // The one-year gap is half a period and reverses both harmonic columns.
  const seasonAt = (slice: number) => [1, 1, -1, -1][slice % 4] * (slice >= 12 ? -1 : 1);
  const stableSeasonalValues = stableValues.map((value, slice) => value + 12 * seasonAt(slice));
  const changedValues = years.map((_, slice) => {
    if (slice >= historySliceCount) return slice === 24 ? 1e20 : -1e20;
    const season = seasonAt(slice);
    const amplitude = [-4, 12, -7][Math.floor(slice / 8)];
    return amplitude * season + (slice % 8 < 4 ? 1 : -1);
  });
  changedValues[16] = NaN;
  const rankDeficientMask = unmasked.map((_, slice) => Number(slice % 2 === 0));
  const options = {
    historySliceCount,
    harmonicCount: 1,
    includeTrend: false,
    minimumSegmentLength: 6,
    maximumBreakCount: 3,
    period
  };
  const cases = [
    {values: changedValues, mask: changedMask},
    {values: stableValues, mask: unmasked},
    {values: stableSeasonalValues, mask: unmasked},
    {values: stableValues, mask: rankDeficientMask}
  ];
  const reference = cases.map(({values, mask}) =>
    findBreakpointsByEnumeration(values, mask, years, options)
  );
  expect(reference).toEqual([[9, 17], [], [], null]);
  expect(
    findBreakpointsByEnumeration(
      stableSeasonalValues,
      unmasked,
      years.map((_, slice) => slice / 2),
      options
    )
  ).toEqual([12]);
  expect(
    findBreakpointsByEnumeration(stableSeasonalValues, unmasked, years, {...options, period: 1})
  ).toBeNull();

  const result = await harness.run(
    new GPURasterBFASTBreakpoints({
      cellCount: cases.length,
      sliceCount,
      values: harness.floats(cases.flatMap(({values}) => values)),
      mask: harness.integers(cases.flatMap(({mask}) => mask)),
      parameters: harness.floats([period]),
      dateAxis: {
        acquisitionTimes: harness.words(
          BigInt64Array.from(years, year => BigInt(year * 4) * SECONDS_PER_QUARTER)
        ),
        temporalContext: CONTEXT
      },
      ...options,
      output: {
        breakCount: harness.output('breakCount', 'uint32', cases.length),
        breakSlices: harness.output(
          'breakSlices',
          'uint32',
          cases.length * options.maximumBreakCount
        ),
        validity: harness.output('validity', 'uint32', cases.length)
      }
    })
  );
  expect(result['validity']).toEqual(reference.map(breaks => Number(breaks !== null)));
  expect(result['breakCount']).toEqual(reference.map(breaks => breaks?.length ?? 0));
  expect(result['breakSlices']).toEqual(
    reference.flatMap(breaks =>
      Array.from(
        {length: options.maximumBreakCount},
        (_, slot) => breaks?.[slot] ?? GPU_RASTER_BFAST_MONITOR_NO_BREAK
      )
    )
  );
});

it('selects breaks below the old residual floor and accepts a full-rank four-second trend', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createRasterTimeSeriesHarness(device);
  const parameters = harness.floats([1]);
  const result = await harness.run(
    [
      {
        name: 'close',
        values: CLOSE_LEVEL_BREAK_FIXTURE,
        includeTrend: false,
        minimumSegmentLength: 4
      },
      {name: 'line', values: [0, 1, 2, 3], includeTrend: true, minimumSegmentLength: 3}
    ].map(
      ({name, values, includeTrend, minimumSegmentLength}) =>
        new GPURasterBFASTBreakpoints({
          id: name,
          cellCount: 1,
          sliceCount: values.length,
          values: harness.floats(values),
          parameters,
          dateAxis: {
            acquisitionTimes: harness.words(
              BigInt64Array.from(values, (_, slice) => BigInt(slice))
            ),
            temporalContext: CONTEXT
          },
          harmonicCount: 0,
          includeTrend,
          minimumSegmentLength,
          maximumBreakCount: 2,
          output: {
            breakCount: harness.output(`${name}-count`, 'uint32', 1),
            breakSlices: harness.output(`${name}-breaks`, 'uint32', 2),
            validity: harness.output(`${name}-validity`, 'uint32', 1)
          }
        })
    )
  );
  expect(result['close-validity']).toEqual([1]);
  expect(result['close-count']).toEqual([2]);
  expect(result['close-breaks']).toEqual([4, 8]);
  expect(result['line-validity']).toEqual([1]);
  expect(result['line-count']).toEqual([0]);
  expect(result['line-breaks']).toEqual([
    GPU_RASTER_BFAST_MONITOR_NO_BREAK,
    GPU_RASTER_BFAST_MONITOR_NO_BREAK
  ]);
});

it('finds the global two-break minimum even though the one-break minimum uses a different split', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createRasterTimeSeriesHarness(device);
  const sliceCount = LEVEL_BREAK_FIXTURE.length;
  const common = {
    cellCount: 1,
    sliceCount,
    values: harness.floats(LEVEL_BREAK_FIXTURE),
    parameters: harness.floats([1]),
    dateAxis: {
      acquisitionTimes: harness.words(
        BigInt64Array.from({length: sliceCount}, (_, slice) => BigInt(slice) * SECONDS_PER_QUARTER)
      ),
      temporalContext: CONTEXT
    },
    harmonicCount: 0,
    includeTrend: false,
    minimumSegmentLength: 4
  };
  const result = await harness.run(
    [1, 2].map(
      maximumBreakCount =>
        new GPURasterBFASTBreakpoints({
          ...common,
          id: `levels-${maximumBreakCount}`,
          maximumBreakCount,
          output: {
            breakCount: harness.output(`count-${maximumBreakCount}`, 'uint32', 1),
            breakSlices: harness.output(`breaks-${maximumBreakCount}`, 'uint32', maximumBreakCount),
            validity: harness.output(`validity-${maximumBreakCount}`, 'uint32', 1)
          }
        })
    )
  );
  const years = LEVEL_BREAK_FIXTURE.map((_, slice) => slice / 4);
  const mask = years.map(() => 1);
  for (const maximumBreakCount of [1, 2]) {
    const reference = findBreakpointsByEnumeration(LEVEL_BREAK_FIXTURE, mask, years, {
      ...common,
      historySliceCount: sliceCount,
      maximumBreakCount
    });
    expect(reference).toEqual(maximumBreakCount === 1 ? [8] : [4, 12]);
    expect(result[`breaks-${maximumBreakCount}`]).toEqual(reference);
    expect(result[`count-${maximumBreakCount}`]).toEqual([maximumBreakCount]);
    expect(result[`validity-${maximumBreakCount}`]).toEqual([1]);
  }
});

it('calibrates both tails and horizon while preserving fixed-history monitor outputs', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createRasterTimeSeriesHarness(device);
  const monitoringSliceCount = 16;
  const historySliceCount = MONITOR_HISTORY.length;
  const sliceCount = historySliceCount + monitoringSliceCount;
  const zeros = new Array<number>(monitoringSliceCount).fill(0);
  const ones = zeros.map(() => 1);
  const firstSignal = 1 + 12 * Math.sqrt(2 / 7);
  const lastSignal = ((-2.5 * 8) / Math.sqrt(7)) * Math.sqrt(2 * Math.log(3));
  const cases = [
    {
      monitoring: [firstSignal, 1000, -1, ...zeros.slice(3)],
      mask: ones.map((_, slice) => Number(slice === 0))
    },
    {monitoring: [...zeros.slice(1), lastSignal], mask: ones},
    {monitoring: zeros, mask: zeros},
    {monitoring: zeros, mask: ones},
    {monitoring: [...zeros.slice(1), 100], mask: ones},
    {monitoring: zeros, mask: ones, missingHistory: true}
  ];
  const cellCount = cases.length;
  const expected = cases.map(({monitoring, mask, missingHistory}) =>
    missingHistory
      ? NaN
      : getMonitorProbabilityForFixture(getMonitorStatisticForFixture(monitoring, mask))
  );
  expect(expected[0]).toBeCloseTo(0.15, 12);
  expect(expected[1]).toBeCloseTo(0.06, 12);
  expect(expected[2]).toBeNaN();
  expect(expected[3]).toBe(1);
  expect(expected[4]).toBe(0.02);
  expect(expected[5]).toBeNaN();
  const common = {
    cellCount,
    sliceCount,
    historySliceCount,
    includeTrend: false,
    harmonicCount: 0,
    values: harness.floats(
      cases.flatMap(({monitoring, missingHistory}) => [
        ...(missingHistory ? MONITOR_HISTORY.map(() => NaN) : MONITOR_HISTORY),
        ...monitoring
      ])
    ),
    mask: harness.integers(cases.flatMap(({mask}) => [...MONITOR_HISTORY.map(() => 1), ...mask])),
    parameters: harness.floats(
      getGPURasterBFASTMonitorParameterValues({bandwidth: 0.25, criticalValue: 2})
    ),
    dateAxis: {
      acquisitionTimes: harness.words(
        BigInt64Array.from({length: sliceCount}, (_, slice) => BigInt(slice) * SECONDS_PER_QUARTER)
      ),
      temporalContext: CONTEXT
    }
  };
  const settings = {bandwidth: 0.25, monitoringHorizon: 3, quantiles: MONITOR_TEST_QUANTILES};
  const oversizedTarget = new Float32Array(13).fill(-1);
  const table = harness.floats(
    getGPURasterBFASTMOSUMCalibrationValues(settings, oversizedTarget.subarray(1))
  );
  const malformed = getGPURasterBFASTMOSUMCalibrationValues(settings);
  malformed[6] = 2;
  const results = await harness.run(
    [
      {name: 'legacy', calibration: undefined, publishProcess: true},
      {name: 'calibrated', calibration: table, publishProcess: true},
      {name: 'scratch', calibration: table, publishProcess: false},
      {
        name: 'short',
        calibration: harness.floats(
          getGPURasterBFASTMOSUMCalibrationValues({...settings, monitoringHorizon: 2})
        ),
        publishProcess: false
      },
      {
        name: 'wrongBandwidth',
        calibration: harness.floats(
          getGPURasterBFASTMOSUMCalibrationValues({...settings, bandwidth: 0.5})
        ),
        publishProcess: false
      },
      {name: 'malformed', calibration: harness.floats(malformed), publishProcess: false},
      {name: 'legacyHarmonic', calibration: undefined, publishProcess: true, harmonicCount: 1},
      {name: 'harmonic', calibration: table, publishProcess: true, harmonicCount: 1}
    ].map(
      ({name, calibration, publishProcess, harmonicCount = 0}) =>
        new GPURasterBFASTMonitor({
          ...common,
          id: name,
          harmonicCount,
          mosumCalibration: calibration,
          output: {
            coefficients: harness.output(
              `${name}-coefficients`,
              'float32',
              cellCount * (1 + 2 * harmonicCount)
            ),
            scores: harness.output(`${name}-scores`, 'float32', cellCount * 2),
            cellSummary: harness.output(`${name}-summary`, 'uint32', cellCount * 3),
            process: publishProcess
              ? harness.output(`${name}-process`, 'float32', cellCount * monitoringSliceCount)
              : undefined,
            pValue: calibration
              ? harness.output(`${name}-probability`, 'float32', cellCount)
              : undefined
          }
        })
    )
  );
  for (const field of ['coefficients', 'scores', 'summary', 'process']) {
    expect(results[`calibrated-${field}`]).toEqual(results[`legacy-${field}`]);
    expect(results[`harmonic-${field}`]).toEqual(results[`legacyHarmonic-${field}`]);
  }
  expect(results['scratch-probability']).toEqual(results['calibrated-probability']);
  expect(results['calibrated-process'][0]).toBeCloseTo(1.5 * Math.SQRT2, 5);
  expect(results['calibrated-process'].slice(1, monitoringSliceCount).every(Number.isNaN)).toBe(
    true
  );
  for (const [cell, probability] of expected.entries()) {
    const actual = results['calibrated-probability'][cell];
    if (Number.isNaN(probability)) {
      expect(actual).toBeNaN();
    } else {
      expect(Number.isFinite(actual)).toBe(true);
      expect(Math.abs(actual - probability)).toBeLessThan(2e-5);
    }
  }
  expect(results['short-probability'][0]).toBeCloseTo(0.15, 5);
  expect(results['short-probability'].slice(1).every(Number.isNaN)).toBe(true);
  expect(results['wrongBandwidth-probability'].every(Number.isNaN)).toBe(true);
  expect(results['malformed-probability'].every(Number.isNaN)).toBe(true);
  expect(results['harmonic-summary'][1]).toBe(0);
  expect(results['harmonic-probability'].every(Number.isNaN)).toBe(true);
});

it('matches the analytical two-sided monitor law at the full-window horizon', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createRasterTimeSeriesHarness(device);
  const historySliceCount = MONITOR_HISTORY.length;
  const sliceCount = 2 * historySliceCount;
  const expectedStatistic = 2;
  // At the last slice the complete MOSUM window is entirely in monitoring.
  // Its lone nonzero observation produces |MOSUM| = 2 * sqrt(2).
  const lastSignal = (expectedStatistic * Math.SQRT2 * 8) / Math.sqrt(7);
  const result = await harness.run(
    new GPURasterBFASTMonitor({
      cellCount: 1,
      sliceCount,
      historySliceCount,
      harmonicCount: 0,
      includeTrend: false,
      values: harness.floats([...MONITOR_HISTORY, 0, 0, 0, 0, 0, 0, 0, lastSignal]),
      parameters: harness.floats(
        getGPURasterBFASTMonitorParameterValues({bandwidth: 1, criticalValue: 1.99})
      ),
      mosumCalibration: harness.floats(getGPURasterBFASTInterceptMOSUMCalibrationValues()),
      dateAxis: {
        acquisitionTimes: harness.words(
          BigInt64Array.from({length: sliceCount}, (_, slice) => BigInt(slice))
        ),
        temporalContext: CONTEXT
      },
      output: {
        coefficients: harness.output('coefficients', 'float32', 1),
        scores: harness.output('scores', 'float32', 2),
        cellSummary: harness.output('summary', 'uint32', 3),
        process: harness.output('process', 'float32', historySliceCount),
        pValue: harness.output('pValue', 'float32', 1)
      }
    })
  );
  expect(result['summary']).toEqual([15, 0, 8]);
  expect(result['process'][7]).toBeCloseTo(2 * Math.SQRT2, 5);
  expect(result['pValue'][0]).toBeCloseTo(getBrownianMaximumTail(expectedStatistic), 5);
});

it('withholds trend-model p-values at equal observation counts and different date leverage', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createRasterTimeSeriesHarness(device);
  const historySliceCount = MONITOR_HISTORY.length;
  const monitoringSliceCount = 16;
  const sliceCount = historySliceCount + monitoringSliceCount;
  const values = [...MONITOR_HISTORY, ...new Array<number>(monitoringSliceCount).fill(0)];
  const result = await harness.run(
    new GPURasterBFASTMonitor({
      cellCount: 2,
      sliceCount,
      historySliceCount,
      harmonicCount: 0,
      includeTrend: true,
      values: harness.floats([...values, ...values]),
      mask: harness.integers([
        ...values.map((_, slice) => Number(slice < 16)),
        ...values.map((_, slice) => Number(slice < 8 || slice >= 16))
      ]),
      parameters: harness.floats(
        getGPURasterBFASTMonitorParameterValues({bandwidth: 1, criticalValue: 2})
      ),
      mosumCalibration: harness.floats(getGPURasterBFASTInterceptMOSUMCalibrationValues()),
      dateAxis: {
        acquisitionTimes: harness.words(
          BigInt64Array.from(
            {length: sliceCount},
            (_, slice) => BigInt(slice + (slice >= 16 ? 400 : 0)) * SECONDS_PER_QUARTER
          )
        ),
        temporalContext: CONTEXT
      },
      output: {
        coefficients: harness.output('coefficients', 'float32', 4),
        scores: harness.output('scores', 'float32', 4),
        cellSummary: harness.output('summary', 'uint32', 6),
        pValue: harness.output('pValue', 'float32', 2)
      }
    })
  );
  expect(result['summary'].slice(1, 3)).toEqual([0, 8]);
  expect(result['summary'].slice(4, 6)).toEqual([0, 8]);
  expect(result['scores'][3]).toBeGreaterThan(result['scores'][1]);
  expect(result['pValue']).toEqual([NaN, NaN]);
});
