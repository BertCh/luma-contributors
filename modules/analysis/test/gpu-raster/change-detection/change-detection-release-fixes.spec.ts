// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {GPUChangeDetection} from '../../../src/raster-analysis/change-detection/gpu-change-detection';
import {getGPUChangeDetectionParameterValues} from '../../../src/raster-analysis/change-detection/change-detection-parameters';
import {requireTestDevice} from '../../utils/require-test-device';
import {createRasterTimeSeriesHarness} from '../raster-time-series/raster-time-series-test-utils';
import {detectChangeOnCPU} from './change-detection-cpu';

it('F5 preserves Welch statistics and significance when units scale both ways', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scales = [1, 2 ** -40, 2 ** 40, 2 ** -80, 2 ** 70];
  const baseSeries = [
    [0, 1, 10, 11],
    [0, 2, 12, 13]
  ];
  const cells = baseSeries.flatMap(series =>
    scales.map(scale => series.map(value => value * scale))
  );
  const slices = Float32Array.from(cells.flat());
  const cellCount = cells.length;
  const settings = {beforeSlice: 0, afterSlice: 3, splitSlice: 2};
  const expected = detectChangeOnCPU({slices, cellCount, sliceCount: 4, ...settings});
  const harness = createRasterTimeSeriesHarness(device);
  const actual = await harness.run(
    new GPUChangeDetection({
      slices: harness.floats(slices),
      parameters: harness.floats(getGPUChangeDetectionParameterValues(settings)),
      cellCount,
      sliceCount: 4,
      output: {
        tStatistic: harness.output('tStatistic', 'float32', cellCount),
        tDegreesOfFreedom: harness.output('tDegreesOfFreedom', 'float32', cellCount),
        tPValue: harness.output('tPValue', 'float32', cellCount),
        significance: harness.output('significance', 'uint32', cellCount)
      }
    })
  );
  expect(actual['significance']).toEqual(Array.from(expected.significance));
  expect(actual['significance'].slice(0, scales.length)).toEqual(scales.map(() => 1));
  for (const [key, tolerance] of [
    ['tStatistic', 2e-5],
    ['tDegreesOfFreedom', 2e-5],
    ['tPValue', 1e-5]
  ] as const) {
    for (let cell = 0; cell < cellCount; cell++) {
      expect(Math.abs(actual[key][cell] - expected[key][cell])).toBeLessThan(tolerance);
      const base = Math.floor(cell / scales.length) * scales.length;
      expect(Math.abs(actual[key][cell] - actual[key][base])).toBeLessThan(tolerance);
    }
  }
});

it('M4 returns finite percent increases and decreases even when the old intermediate overflows', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scale = 2 ** 122;
  const slices = Float32Array.of(scale, 2 * scale, 2 * scale, scale, -(2 ** 127), 2 ** 127);
  const settings = {beforeSlice: 0, afterSlice: 1};
  const cellCount = slices.length / 2;
  const expected = detectChangeOnCPU({slices, cellCount, sliceCount: 2, ...settings});
  const harness = createRasterTimeSeriesHarness(device);
  const actual = await harness.run(
    new GPUChangeDetection({
      slices: harness.floats(slices),
      parameters: harness.floats(getGPUChangeDetectionParameterValues(settings)),
      cellCount,
      sliceCount: 2,
      output: {percentChange: harness.output('percentChange', 'float32', cellCount)}
    })
  );
  expect(Array.from(expected.percentChange)).toEqual([100, -50, 200]);
  expect(actual['percentChange']).toHaveLength(cellCount);
  actual['percentChange'].forEach((value, cell) => {
    expect(Math.abs(value - expected.percentChange[cell])).toBeLessThan(1e-4);
  });
});

it('M5 retains tiny and large multiband norms', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const tiny = 2 ** -80;
  const large = 2 ** 80;
  const slices = Float32Array.of(0, 0, tiny, 0, 0, 0, 3 * large, -4 * large, 1, 2, 1, 2);
  const settings = {beforeSlice: 0, afterSlice: 1};
  const cellCount = 3;
  const bandCount = 2;
  const expected = detectChangeOnCPU({slices, cellCount, sliceCount: 2, bandCount, ...settings});
  const harness = createRasterTimeSeriesHarness(device);
  const actual = await harness.run(
    new GPUChangeDetection({
      slices: harness.floats(slices),
      parameters: harness.floats(getGPUChangeDetectionParameterValues(settings)),
      cellCount,
      sliceCount: 2,
      bandCount,
      output: {changeMagnitude: harness.output('changeMagnitude', 'float32', cellCount)}
    })
  );
  expect(Array.from(expected.changeMagnitude)).toEqual([tiny, 5 * large, 0]);
  expect(actual['changeMagnitude']).toHaveLength(cellCount);
  expect(Math.abs(actual['changeMagnitude'][0] / expected.changeMagnitude[0] - 1)).toBeLessThan(
    2e-6
  );
  expect(Math.abs(actual['changeMagnitude'][1] / expected.changeMagnitude[1] - 1)).toBeLessThan(
    2e-6
  );
  expect(actual['changeMagnitude'][2]).toBe(0);
});
