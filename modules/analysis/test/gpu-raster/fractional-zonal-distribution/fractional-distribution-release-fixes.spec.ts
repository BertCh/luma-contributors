// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {GPU_RASTER_FRACTIONAL_ZONAL_DISTRIBUTION_STATUS as STATUS} from '../../../src/raster-analysis/gpu-raster-fractional-zonal-distribution';
import {makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid/index';
import {GPURasterFractionalZonalDistributionOperation} from '../../../src/raster-analysis/raster-zonal-statistics/gpu-raster-fractional-zonal-distribution-operation';
import {computeRasterFractionalZonalDistributionOnCPU} from '../../../src/raster-analysis/raster-zonal-statistics/cpu-raster-fractional-zonal-distribution-operation';
import {runOperationGraph} from '../../utils/mixed-execution-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  createUnitDistributionInput,
  DISTRIBUTION_PROPS,
  FRACTIONAL_MOMENT_RANGE_CASES,
  getDistributionGraphInputs
} from './raster-fractional-zonal-distribution-operation-fixture';

it.each(FRACTIONAL_MOMENT_RANGE_CASES)('$name', async fixture => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input = createUnitDistributionInput(
    Float32Array.from(fixture.values),
    Float32Array.of(0.5)
  );
  input.observationWeights = Float32Array.from(fixture.weights);
  const options = {
    grid: makeGPURasterMetadata({width: fixture.values.length, height: 1}),
    zoneCount: 1
  };
  const cpu = computeRasterFractionalZonalDistributionOnCPU(input, options);
  expect(cpu.sampleVariance[0]).toBe(fixture.sampleVariance);
  const rows = await runOperationGraph(device, {
    inputs: getDistributionGraphInputs(input),
    operations: [
      new GPURasterFractionalZonalDistributionOperation({
        ...DISTRIBUTION_PROPS,
        ...options,
        probabilityCount: 1
      })
    ],
    outputs: ['means', 'sampleVariances', 'populationVariances', 'validity', 'status']
  });
  // WGSL permits flushing a subnormal arithmetic result (here the dominant-weight mean 2^-138);
  // the variance words are assembled exactly and must match.
  const meanIsSubnormal = cpu.mean[0] !== 0 && Math.abs(cpu.mean[0]) < 2 ** -126;
  expect(
    meanIsSubnormal && rows['means'][0] === 0 ? Float32Array.of(cpu.mean[0]) : rows['means']
  ).toEqual(cpu.mean);
  expect(rows['sampleVariances']).toEqual(cpu.sampleVariance);
  expect(rows['populationVariances']).toEqual(cpu.populationVariance);
  expect(Array.from(rows['validity'])).toEqual([1]);
  expect(Array.from(rows['status'])).toEqual([0]);
});

it.each([
  {name: 'positive but inaccurate divisor', weights: [1, 5 * 2 ** -25], status: 0},
  {
    name: 'overflowing pair product',
    weights: [2 ** 100, 2 ** 60],
    status: STATUS.NON_FINITE_RESULT
  },
  {name: 'overflowing squared total', weights: [2 ** 63, 2 ** 63], status: 0},
  {name: 'underflowing sum of squares', weights: [2 ** -100, 2 ** -100], status: 0}
])('computes reliability support with $name', async ({weights, status}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input = createUnitDistributionInput(Float32Array.of(0, 1), Float32Array.of(0.5));
  input.observationWeights = Float32Array.from(weights);
  const rows = await runOperationGraph(device, {
    inputs: getDistributionGraphInputs(input),
    operations: [
      new GPURasterFractionalZonalDistributionOperation({
        ...DISTRIBUTION_PROPS,
        grid: makeGPURasterMetadata({width: 2, height: 1}),
        probabilityCount: 1
      })
    ],
    outputs: Object.values(DISTRIBUTION_PROPS.output)
  });
  expect(rows['status'][0]).toBe(status);
  expect(rows['weightSums'][0]).toBe(Math.fround(weights[0] + weights[1]));
  expect(rows['squaredWeightSums'][0]).toBe(Math.fround(weights[0] ** 2 + weights[1] ** 2));
  if (status === 0) expect(rows['sampleVariances'][0]).toBeCloseTo(0.5, 6);
  else expect(rows['sampleVariances'][0]).toBeNaN();
});

it.each([
  {weights: [1, 2 ** -26, 0], maximum: 1},
  {weights: [1, 0, 0], maximum: 0}
])('returns the inverse-CDF endpoint over positive weights $weights', async ({
  weights,
  maximum
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input = createUnitDistributionInput(Float32Array.of(0, 1, 2), Float32Array.of(0, 1));
  input.observationWeights = Float32Array.from(weights);
  const rows = await runOperationGraph(device, {
    inputs: getDistributionGraphInputs(input),
    operations: [
      new GPURasterFractionalZonalDistributionOperation({
        ...DISTRIBUTION_PROPS,
        grid: makeGPURasterMetadata({width: 3, height: 1}),
        probabilityCount: 2,
        quantileMethod: 'inverse-cdf'
      })
    ],
    outputs: ['quantiles', 'quantileValidity']
  });
  expect(Array.from(rows['quantiles'])).toEqual([0, maximum]);
  expect(Array.from(rows['quantileValidity'])).toEqual([1, 1]);
});
