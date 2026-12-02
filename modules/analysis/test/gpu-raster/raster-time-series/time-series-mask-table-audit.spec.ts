// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {
  GPURasterCOLDMonitor,
  GPU_RASTER_COLD_MONITOR_NO_BREAK,
  getGPURasterCOLDMonitorParameterValues
} from '../../../src/raster-analysis/raster-time-series/gpu-raster-cold-monitor';
import {
  GPURasterHANTS,
  getGPURasterHANTSParameterValues
} from '../../../src/raster-analysis/raster-time-series/gpu-raster-hants';
import {GPU_RASTER_SECONDS_PER_YEAR} from '../../../src/raster-analysis/raster-time-series/raster-irregular-date-axis';
import {requireTestDevice} from '../../utils/require-test-device';
import {createRasterTimeSeriesHarness} from './raster-time-series-test-utils';

const SLICE_COUNT = 70;
const SLICES = Array.from({length: SLICE_COUNT}, (_, slice) => slice);

const sliceBit = (slice: number) => 1n << BigInt(slice);

function makeBitset(slices: readonly number[]): bigint {
  return slices.reduce((selection, slice) => selection | sliceBit(slice), 0n);
}

function selectSlices(selection: bigint): number[] {
  return SLICES.filter(slice => (selection & sliceBit(slice)) !== 0n);
}

function predict(design: number[][], coefficients: number[], slice: number): number {
  return design[slice].reduce((sum, value, column) => sum + value * coefficients[column], 0);
}

/** Small, well-conditioned normal-equation fit in binary64, independent of the GPU QR solver. */
function fitSelection(values: Float32Array, design: number[][], selection: bigint): number[] {
  const kept = selectSlices(selection);
  const columns = design[0].length;
  const matrix = Array.from({length: columns}, (_, row) =>
    Array.from({length: columns + 1}, (_, column) =>
      kept.reduce(
        (sum, slice) =>
          sum + design[slice][row] * (column === columns ? values[slice] : design[slice][column]),
        0
      )
    )
  );
  for (let column = 0; column < columns; column++) {
    const diagonal = matrix[column][column];
    for (let entry = column; entry <= columns; entry++) matrix[column][entry] /= diagonal;
    for (let row = 0; row < columns; row++) {
      if (row === column) continue;
      const factor = matrix[row][column];
      for (let entry = column; entry <= columns; entry++) {
        matrix[row][entry] -= factor * matrix[column][entry];
      }
    }
  }
  return matrix.map(row => row[columns]);
}

function signal(design: number[][], coefficients: number[]): Float32Array {
  return Float32Array.from(
    SLICES,
    slice => predict(design, coefficients, slice) + ((slice % 7) - 3) * 0.03
  );
}

function expectSeriesClose(actual: number[], expected: number[]): void {
  expect(actual).toHaveLength(expected.length);
  expected.forEach((value, index) => {
    expect(Math.abs(actual[index] - value)).toBeLessThan(3e-4);
  });
}

it('audits COLD selected history across words, including excluded positions and a segment restart', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const secondsPerSlice = 4_000_000;
  const design = SLICES.map(slice => {
    const years = ((slice - (SLICE_COUNT - 1) / 2) * secondsPerSlice) / GPU_RASTER_SECONDS_PER_YEAR;
    return [1, years, Math.cos(2 * Math.PI * years), Math.sin(2 * Math.PI * years)];
  });
  const clean = signal(design, [2, 0.04, 0.4, 0.35]);
  const partial = clean.slice();
  const partialMask = new Uint32Array(SLICE_COUNT).fill(1);
  partialMask[3] = 0;
  partialMask[17] = 0;
  partial[43] = NaN;
  // includedMask uses the ordinal among usable observations, not the original slice number.
  const observed = SLICES.filter(slice => partialMask[slice] && Number.isFinite(partial[slice]));
  const excluded = [30, 32, 62, 64].map(position => observed[position]);
  for (const slice of excluded) partial[slice] += 25;
  const breakSlice = 33;
  const changed = Float32Array.from(
    clean,
    (value, slice) => value + (slice >= breakSlice ? 10 : 0)
  );
  const all = makeBitset(SLICES);
  const cases = [
    {values: clean, mask: new Uint32Array(SLICE_COUNT).fill(1), history: [all]},
    {values: clean, mask: new Uint32Array(SLICE_COUNT), history: []},
    {values: partial, mask: partialMask, history: [makeBitset(observed) & ~makeBitset(excluded)]},
    {
      values: changed,
      mask: new Uint32Array(SLICE_COUNT).fill(1),
      history: [makeBitset(SLICES.slice(0, breakSlice)), makeBitset(SLICES.slice(breakSlice))]
    }
  ];
  const harness = createRasterTimeSeriesHarness(device);
  const maximumSegmentCount = 2;
  const records = cases.length * maximumSegmentCount;
  const result = await harness.run(
    new GPURasterCOLDMonitor({
      cellCount: cases.length,
      sliceCount: SLICE_COUNT,
      bandCount: 1,
      minimumObservations: 8,
      consecutiveCount: 3,
      maximumCoefficientCount: 4,
      maximumSegmentCount,
      values: harness.floats(cases.flatMap(({values}) => Array.from(values))),
      mask: harness.integers(cases.flatMap(({mask}) => Array.from(mask))),
      parameters: harness.floats(
        getGPURasterCOLDMonitorParameterValues({
          changeThreshold: 16,
          outlierThreshold: 36,
          minimumSpanYears: 0.25,
          maximumInitializationGapYears: 0.5,
          minimumRMSE: [0.5]
        })
      ),
      dateAxis: {
        acquisitionTimes: harness.words(
          BigInt64Array.from(SLICES, slice => BigInt(slice * secondsPerSlice))
        ),
        temporalContext: {
          encoding: 'int64-words',
          unit: 'second',
          epoch: 0n,
          axis: {kind: 'irregular'}
        }
      },
      output: {
        segments: harness.output('segments', 'uint32', records * 4),
        coefficients: harness.output('coefficients', 'float32', records * 8),
        segmentStatistics: harness.output('statistics', 'float32', records * 2),
        cellSummary: harness.output('summary', 'uint32', cases.length * 3)
      }
    })
  );
  for (const [cell, {history, values}] of cases.entries()) {
    expect(result['summary'].slice(cell * 3, cell * 3 + 2)).toEqual([
      history.length,
      history.length ? 0 : 1
    ]);
    for (let segment = 0; segment < maximumSegmentCount; segment++) {
      const record = cell * maximumSegmentCount + segment;
      const fields = result['segments'].slice(record * 4, record * 4 + 4);
      const coefficients = result['coefficients'].slice(record * 8, record * 8 + 8);
      if (segment >= history.length) {
        expect(fields).toEqual(Array(4).fill(GPU_RASTER_COLD_MONITOR_NO_BREAK));
        expect(coefficients.every(Number.isNaN)).toBe(true);
        expect(result['statistics'].slice(record * 2, record * 2 + 2).every(Number.isNaN)).toBe(
          true
        );
        continue;
      }
      const kept = selectSlices(history[segment]);
      const nextStart =
        segment + 1 < history.length
          ? selectSlices(history[segment + 1])[0]
          : GPU_RASTER_COLD_MONITOR_NO_BREAK;
      const expected = fitSelection(values, design, history[segment]);
      const residual = kept.reduce(
        (sum, slice) => sum + (values[slice] - predict(design, expected, slice)) ** 2,
        0
      );
      expect(fields).toEqual([kept[0], kept.at(-1), nextStart, 4]);
      expectSeriesClose(coefficients, [...expected, 0, 0, 0, 0]);
      expect(
        Math.abs(result['statistics'][record * 2] - Math.sqrt(residual / (kept.length - 4)))
      ).toBeLessThan(3e-4);
    }
    if (history.length === 0) expect(result['summary'][cell * 3 + 2]).toBe(0);
  }
});

function fitHantsReference(
  values: Float32Array,
  mask: Uint32Array,
  design: number[][],
  passLimit: number
) {
  const tolerance = 0.75;
  const minimumSupport = 4;
  let kept = makeBitset(SLICES.filter(slice => mask[slice] && Number.isFinite(values[slice])));
  if (selectSlices(kept).length < minimumSupport) {
    return {status: 1, diagnostics: [0, 0], removed: [], coefficients: [], fitted: []};
  }
  const removed: number[] = [];
  for (let pass = 0; ; pass++) {
    const coefficients = fitSelection(values, design, kept);
    const fitted = SLICES.map(slice => predict(design, coefficients, slice));
    const selected = selectSlices(kept);
    let worstSlice = -1;
    let worstMagnitude = tolerance;
    for (const slice of selected) {
      const magnitude = Math.abs(values[slice] - fitted[slice]);
      if (magnitude > worstMagnitude) {
        worstMagnitude = magnitude;
        worstSlice = slice;
      }
    }
    const finished = worstSlice < 0 || selected.length <= minimumSupport;
    if (finished || pass === passLimit) {
      return {
        status: finished ? 0 : 8,
        diagnostics: [removed.length, pass + 1],
        removed,
        coefficients,
        fitted
      };
    }
    kept &= ~sliceBit(worstSlice);
    removed.push(worstSlice);
  }
}

it.each([
  4, 8
])('audits HANTS kept bits with a %i-pass removal budget', async rejectionPassCount => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const period = 13;
  const design = SLICES.map(slice => {
    const angle = (2 * Math.PI * (slice - (SLICE_COUNT - 1) / 2)) / period;
    return [1, Math.cos(angle), Math.sin(angle)];
  });
  const clean = signal(design, [4, -0.6, 0.3]);
  const boundaries = [31, 32, 63, 64, 69];
  const partialMask = Uint32Array.from(SLICES, slice =>
    Number(slice % 5 === 0 || boundaries.includes(slice))
  );
  const partial = Float32Array.from(clean, (value, slice) => (partialMask[slice] ? value : 1000));
  partial[35] = NaN;
  const outliers = clean.slice();
  boundaries.forEach((slice, index) => {
    outliers[slice] += [32, -48, 64, -80, 96][index];
  });
  const cases = [
    {values: clean, mask: new Uint32Array(SLICE_COUNT).fill(1)},
    {values: clean, mask: new Uint32Array(SLICE_COUNT)},
    {values: partial, mask: partialMask},
    {values: outliers, mask: new Uint32Array(SLICE_COUNT).fill(1)}
  ];
  const expected = cases.map(({values, mask}) =>
    fitHantsReference(values, mask, design, rejectionPassCount)
  );
  expect(expected[3].removed).toEqual([69, 64, 63, 32, 31].slice(0, rejectionPassCount));
  expect(expected[3].status).toBe(rejectionPassCount === 4 ? 8 : 0);
  const harness = createRasterTimeSeriesHarness(device);
  const result = await harness.run(
    new GPURasterHANTS({
      cellCount: cases.length,
      sliceCount: SLICE_COUNT,
      harmonicCount: 1,
      rejectionSide: 'both',
      rejectionPassCount,
      values: harness.floats(cases.flatMap(({values}) => Array.from(values))),
      mask: harness.integers(cases.flatMap(({mask}) => Array.from(mask))),
      parameters: harness.floats(
        getGPURasterHANTSParameterValues({
          period,
          fitErrorTolerance: 0.75,
          degreeOfOverdetermination: 1
        })
      ),
      output: {
        coefficients: harness.output('coefficients', 'float32', cases.length * 3),
        smoothed: harness.output('smoothed', 'float32', cases.length * SLICE_COUNT),
        status: harness.output('status', 'uint32', cases.length),
        diagnostics: harness.output('diagnostics', 'uint32', cases.length * 2)
      }
    })
  );
  expect(result['status']).toEqual(expected.map(({status}) => status));
  expect(result['diagnostics']).toEqual(expected.flatMap(({diagnostics}) => diagnostics));
  for (const [cell, {coefficients, fitted}] of expected.entries()) {
    const actualCoefficients = result['coefficients'].slice(cell * 3, cell * 3 + 3);
    const actualFitted = result['smoothed'].slice(cell * SLICE_COUNT, (cell + 1) * SLICE_COUNT);
    if (coefficients.length === 0) {
      expect(actualCoefficients.every(Number.isNaN)).toBe(true);
      expect(actualFitted.every(Number.isNaN)).toBe(true);
    } else {
      expectSeriesClose(actualCoefficients, coefficients);
      expectSeriesClose(actualFitted, fitted);
    }
  }
});
