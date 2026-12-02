// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {computeRasterGeometricMedianCompositeOnCPU} from '../../../src/raster-analysis/raster-time-series/cpu-raster-geometric-median-composite-operation';
import {
  GPURasterGeometricMedianComposite,
  getGPURasterGeometricMedianCompositeParameterValues
} from '../../../src/raster-analysis/raster-time-series/gpu-raster-geometric-median-composite';
import {requireTestDevice} from '../../utils/require-test-device';
import {createRasterTimeSeriesHarness} from './raster-time-series-test-utils';

it.each([
  {exponent: -80, bandCount: 1, sliceCount: 3, iterationCount: 1},
  {exponent: 80, bandCount: 2, sliceCount: 3, iterationCount: 3},
  // Four centered terms of 2^126 overflow the initial sum before division by five.
  {exponent: 126, bandCount: 1, sliceCount: 5, iterationCount: 1},
  // Each of 128 reciprocals is finite, but their sum overflows.
  {exponent: -122, bandCount: 1, sliceCount: 128, iterationCount: 1},
  // The ordinary first weight is accumulated before two reciprocals at the clamp overflow.
  {exponent: -80, bandCount: 1, sliceCount: 4, iterationCount: 1}
])('matches the CPU geometric median at 2^$exponent across $sliceCount slices', async fixture => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {exponent, bandCount, sliceCount, iterationCount} = fixture;
  const scale = 2 ** exponent;
  const values = new Float32Array(sliceCount * bandCount);
  let distanceEpsilon = scale / 1024;
  if (sliceCount === 128) {
    values[0] = scale;
    values[1] = scale;
    values[2] = (sliceCount - 2) * scale;
    distanceEpsilon = scale / 16;
  } else if (sliceCount === 5) {
    values.fill(scale, 1);
    distanceEpsilon = 1;
  } else if (sliceCount === 4) {
    values.set([0, scale, scale, 2 * scale]);
    // 1 / 2^-128 overflows, but the input and final displacement can be represented.
    distanceEpsilon = 2 ** -128;
  } else {
    values[2 * bandCount] = 3 * scale;
    if (bandCount === 2) values[2 * bandCount + 1] = -4 * scale;
  }
  const options = {cellCount: 1, sliceCount, bandCount, iterationCount};
  const parameters = getGPURasterGeometricMedianCompositeParameterValues({distanceEpsilon});
  const expected = computeRasterGeometricMedianCompositeOnCPU(values, parameters, options);
  const harness = createRasterTimeSeriesHarness(device);
  const actual = await harness.run(
    new GPURasterGeometricMedianComposite({
      ...options,
      values: harness.floats(values),
      parameters: harness.floats(parameters),
      output: {
        composite: harness.output('composite', 'float32', bandCount),
        status: harness.output('status', 'uint32', 1),
        lastStep: harness.output('lastStep', 'float32', 1)
      }
    })
  );
  expect(actual['status']).toEqual(Array.from(expected.status));
  for (const key of ['composite', 'lastStep'] as const) {
    for (const [index, value] of expected[key].entries()) {
      expect(Math.abs((actual[key][index] - value) / scale)).toBeLessThan(2e-6);
    }
  }
  if (exponent === -80 && sliceCount === 3) {
    expect(actual['composite'][0] / scale).toBeCloseTo(0.6, 6);
    expect(actual['lastStep'][0] / scale).toBeCloseTo(0.4, 6);
  }
});
