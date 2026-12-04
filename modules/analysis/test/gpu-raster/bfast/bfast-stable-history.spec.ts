// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import type {GPUTemporalContext} from '../../../src/analysis-core/contracts/temporal-context';
import {getGPURasterBFASTMOSUMCalibrationValues} from '../../../src/raster-analysis/bfast/bfast-mosum-parameters';
import {
  GPURasterBFASTMonitor,
  getGPURasterBFASTMonitorParameterValues
} from '../../../src/raster-analysis/raster-time-series/gpu-raster-bfast-monitor';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  createRasterTimeSeriesHarness,
  getMaximumAbsoluteDifference
} from '../raster-time-series/raster-time-series-test-utils';
import {MONITOR_TEST_QUANTILES} from './bfast-reference';
import {
  getFarSeasonalFixtures,
  getInterceptStableHistoryFixtures,
  getResponseLimitFixtures,
  getRisingBoundaryFixtures,
  getSecondSpacedTrendFixtures,
  getSeasonalStableHistoryFixtures,
  getWideTrendFixtures,
  monitorStableHistoryByEnumeration
} from './bfast-stable-history-reference';

const CONTEXT: GPUTemporalContext = {
  unit: 'second',
  epoch: 0n,
  encoding: 'int64-words',
  axis: {kind: 'irregular'}
};
const MISSING_SLICE = 0xffffffff;

for (const [name, getFixtures] of [
  ['constant regression', getInterceptStableHistoryFixtures],
  ['trend and seasonal regression', getSeasonalStableHistoryFixtures],
  ['millisecond seasons with a distant forecast', getFarSeasonalFixtures],
  ['millisecond seasons with nonzero high date words', () => getFarSeasonalFixtures(1n << 40n)],
  ['wide-spaced trends', getWideTrendFixtures],
  ['second-spaced trends', getSecondSpacedTrendFixtures],
  ['the rising boundary', getRisingBoundaryFixtures],
  ['the response limit', getResponseLimitFixtures]
] as const) {
  it(`matches float64 stable history and first MOSUM events for ${name}`, async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const {ticks, unit, cases, options} = getFixtures();
    const {
      historySliceCount,
      harmonicCount,
      includeTrend,
      minimumSegmentLength,
      maximumBreakCount
    } = options;
    const sliceCount = ticks.length;
    const cellCount = cases.length;
    const columnCount = (includeTrend ? 2 : 1) + harmonicCount * 2;
    const reference = cases.map(({values, mask}) =>
      monitorStableHistoryByEnumeration(values, mask, ticks, options)
    );
    const harness = createRasterTimeSeriesHarness(device);
    try {
      // A matching bandwidth and horizon would permit a finite fixed-history lookup.
      const calibration = getGPURasterBFASTMOSUMCalibrationValues({
        bandwidth: options.bandwidth,
        monitoringHorizon: 2,
        quantiles: MONITOR_TEST_QUANTILES
      });
      const result = await harness.run(
        new GPURasterBFASTMonitor({
          cellCount,
          sliceCount,
          historySliceCount,
          harmonicCount,
          includeTrend,
          stableHistory: {minimumSegmentLength, maximumBreakCount},
          values: harness.floats(cases.flatMap(({values}) => values)),
          mask: harness.integers(cases.flatMap(({mask}) => mask)),
          parameters: harness.floats(getGPURasterBFASTMonitorParameterValues(options)),
          mosumCalibration: harness.floats(calibration),
          dateAxis: {
            acquisitionTimes: harness.words(BigInt64Array.from(ticks)),
            temporalContext: {...CONTEXT, unit}
          },
          output: {
            coefficients: harness.output('coefficients', 'float32', cellCount * columnCount),
            scores: harness.output('scores', 'float32', cellCount * 2),
            cellSummary: harness.output('cellSummary', 'uint32', cellCount * 3),
            historyStart: harness.output('historyStart', 'uint32', cellCount),
            process: harness.output(
              'process',
              'float32',
              cellCount * (sliceCount - historySliceCount)
            ),
            pValue: harness.output('pValue', 'float32', cellCount)
          }
        })
      );
      expect(result['historyStart']).toEqual(reference.map(({historyStart}) => historyStart));
      expect(result['cellSummary']).toEqual(reference.flatMap(({summary}) => summary));
      expect(result['pValue']).toEqual(cases.map(() => NaN));
      for (const field of ['coefficients', 'scores', 'process'] as const) {
        const expected = reference.flatMap(entry => entry[field]);
        // Slopes per year can be large for second-spaced input. Compare with a relative
        // tolerance above unit magnitude and an absolute tolerance below it.
        const divisor = (entry: number) =>
          Number.isFinite(entry) ? Math.max(1, Math.abs(entry)) : 1;
        const difference = getMaximumAbsoluteDifference(
          result[field].map((value, index) => value / divisor(expected[index])),
          expected.map(value => value / divisor(value))
        );
        expect(difference, field).toBeLessThanOrEqual(2e-4);
      }
    } finally {
      harness.destroy();
    }
  });
}

it('refreshes history and bandwidth status on replay and respects output offsets', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createRasterTimeSeriesHarness(device);
  const {graph} = harness;
  const {ticks, cases, options} = getInterceptStableHistoryFixtures();
  const {values, mask} = cases[1];
  const maskBuffer = createInputBuffer(device, Uint32Array.from(mask));
  const parameterValues = getGPURasterBFASTMonitorParameterValues(options);
  const parameterBuffer = createInputBuffer(device, parameterValues);
  const startBuffer = createOutputBuffer(device, 3);
  const summaryBuffer = createOutputBuffer(device, 5);
  const coefficientBuffer = createOutputBuffer(device, 1);
  const scoreBuffer = createOutputBuffer(device, 2);
  const processBuffer = createOutputBuffer(device, 4);
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    startBuffer.write(Uint32Array.of(20, 0, 21));
    summaryBuffer.write(Uint32Array.of(30, 0, 0, 0, 31));
    const importBuffer = (id: string, buffer: typeof maskBuffer) =>
      graph.importBuffer({id, byteLength: buffer.byteLength, usage: buffer.usage}, buffer);
    const maskView = graph.createDataView(importBuffer('mask', maskBuffer), {
      format: 'uint32',
      length: mask.length
    });
    const parameters = graph.createDataView(importBuffer('parameters', parameterBuffer), {
      format: 'float32',
      length: parameterValues.length
    });
    const floatOutput = (name: string, buffer: typeof coefficientBuffer, length: number) =>
      graph.createDataView(importBuffer(name, buffer), {format: 'float32', length});
    const historyStart = graph.createDataView(importBuffer('start', startBuffer), {
      format: 'uint32',
      length: 1,
      byteOffset: 4
    });
    const cellSummary = graph.createDataView(importBuffer('summary', summaryBuffer), {
      format: 'uint32',
      length: 3,
      byteOffset: 4
    });
    graph.add(
      new GPURasterBFASTMonitor({
        cellCount: 1,
        sliceCount: ticks.length,
        historySliceCount: options.historySliceCount,
        stableHistory: {
          minimumSegmentLength: options.minimumSegmentLength,
          maximumBreakCount: options.maximumBreakCount
        },
        harmonicCount: options.harmonicCount,
        includeTrend: options.includeTrend,
        values: harness.floats(values),
        mask: maskView,
        parameters,
        dateAxis: {
          acquisitionTimes: harness.words(BigInt64Array.from(ticks)),
          temporalContext: CONTEXT
        },
        output: {
          coefficients: floatOutput('coefficients', coefficientBuffer, 1),
          scores: floatOutput('scores', scoreBuffer, 2),
          process: floatOutput('process', processBuffer, 4),
          historyStart,
          cellSummary
        }
      })
    );
    compiled = graph.compile();
    submitGraph(device, compiled, undefined);
    expect(await readUint32(startBuffer)).toEqual([20, 9, 21]);
    expect(await readUint32(summaryBuffer)).toEqual([30, 18, 0, 7, 31]);
    expect((await readFloat32(coefficientBuffer))[0]).toBeCloseTo(69 / 7, 5);
    expect((await readFloat32(scoreBuffer))[0]).toBeCloseTo(22 / 7, 5);
    expect((await readFloat32(processBuffer))[2]).toBeGreaterThan(Math.SQRT2);

    // Bypass the packer to simulate invalid contents arriving in a GPU-resident parameter view.
    parameterBuffer.write(Float32Array.of(parameterValues[0], 0, parameterValues[2]));
    submitGraph(device, compiled, undefined);
    expect(await readUint32(startBuffer)).toEqual([20, 9, 21]);
    expect(await readUint32(summaryBuffer)).toEqual([30, MISSING_SLICE, 4, 7, 31]);
    expect(await readFloat32(coefficientBuffer)).toEqual([NaN]);
    expect(await readFloat32(scoreBuffer)).toEqual([NaN, NaN]);
    expect(await readFloat32(processBuffer)).toEqual([NaN, NaN, NaN, NaN]);

    parameterBuffer.write(parameterValues);
    maskBuffer.write(
      Uint32Array.from(mask, (value, slice) => (slice < options.historySliceCount ? 0 : value))
    );
    submitGraph(device, compiled, undefined);
    expect(await readUint32(startBuffer)).toEqual([20, MISSING_SLICE, 21]);
    expect(await readUint32(summaryBuffer)).toEqual([30, MISSING_SLICE, 3, 0, 31]);
  } finally {
    try {
      compiled?.destroy();
    } finally {
      harness.destroy();
      maskBuffer.destroy();
      parameterBuffer.destroy();
      startBuffer.destroy();
      summaryBuffer.destroy();
      coefficientBuffer.destroy();
      scoreBuffer.destroy();
      processBuffer.destroy();
    }
  }
});
