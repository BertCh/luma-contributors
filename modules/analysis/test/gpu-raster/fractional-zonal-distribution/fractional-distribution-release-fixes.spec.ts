// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {GPU_RASTER_FRACTIONAL_ZONAL_DISTRIBUTION_STATUS as STATUS} from '../../../src/raster-analysis/gpu-raster-fractional-zonal-distribution';
import {makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid/index';
import {GPURasterFractionalZonalDistributionOperation} from '../../../src/raster-analysis/raster-zonal-statistics/gpu-raster-fractional-zonal-distribution-operation';
import {
  computeRasterFractionalZonalDistributionOnCPU,
  CPURasterFractionalZonalDistributionOperation
} from '../../../src/raster-analysis/raster-zonal-statistics/cpu-raster-fractional-zonal-distribution-operation';
import {runOperationGraph} from '../../utils/mixed-execution-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  createBalancedStripeFixture,
  FRACTIONAL_CENTERED_VARIANCE_LIMIT_CASE,
  FRACTIONAL_FIRST_MOMENT_CASES,
  getExactFractionalDistributionMoments,
  getFloat32Word,
  getSortedFractionalEndpoints
} from './fractional-distribution-exact-reference';
import {
  createUnitDistributionInput,
  DISTRIBUTION_PROPS,
  FRACTIONAL_MOMENT_RANGE_CASES,
  getDistributionGraphInputs
} from './raster-fractional-zonal-distribution-operation-fixture';

it('matches binary-rational moments for the exceptional zones', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const cases = FRACTIONAL_FIRST_MOMENT_CASES;
  const values = Float32Array.from(cases.flatMap(fixture => fixture.values));
  const input = createUnitDistributionInput(values, Float32Array.of(0.5));
  input.observationWeights = Float32Array.from(cases.flatMap(fixture => fixture.weights));
  input.coverage.zoneIds = Uint32Array.from(
    cases.flatMap((fixture, zone) => fixture.values.map(() => zone))
  );
  input.coverage.zoneValidity = new Uint32Array(cases.length).fill(1);
  const props = {
    ...DISTRIBUTION_PROPS,
    grid: makeGPURasterMetadata({width: values.length, height: 1}),
    zoneCount: cases.length,
    probabilityCount: 1
  };
  const rows = await runOperationGraph(device, {
    inputs: getDistributionGraphInputs(input),
    operations: [new GPURasterFractionalZonalDistributionOperation(props)],
    outputs: ['means', 'populationVariances', 'sampleVariances', 'validity', 'status']
  });
  const cpu = computeRasterFractionalZonalDistributionOnCPU(input, props);
  for (const [zone, {name, values: zoneValues, weights}] of cases.entries()) {
    const exact = getExactFractionalDistributionMoments(zoneValues, weights);
    expect(getFloat32Word(rows['means'][zone]), name).toBe(getFloat32Word(exact.mean));
    expect(getFloat32Word(cpu.mean[zone]), name).toBe(getFloat32Word(exact.mean));
    for (const [port, field] of [
      ['populationVariances', 'populationVariance'],
      ['sampleVariances', 'sampleVariance']
    ] as const) {
      // Four float32 epsilons relative to the exact variance, even at tiny magnitudes.
      expect(Math.abs(rows[port][zone] - exact[field]), `${name} ${field}`).toBeLessThanOrEqual(
        Math.abs(exact[field]) * 2 ** -21
      );
      expect(cpu[field][zone], name).toBe(exact[field]);
    }
  }
  expect(rows['validity']).toEqual(new Uint32Array(cases.length).fill(1));
  expect(rows['status']).toEqual(new Uint32Array(cases.length));
});

it('publishes positive zero for the balanced zone across 256 stripes', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {values, weights, width, height} = createBalancedStripeFixture();
  const input = createUnitDistributionInput(Float32Array.from(values), Float32Array.of(0.5));
  input.observationWeights = Float32Array.from(weights);
  const props = {
    ...DISTRIBUTION_PROPS,
    grid: makeGPURasterMetadata({width, height}),
    probabilityCount: 1
  };
  const rows = await runOperationGraph(device, {
    inputs: getDistributionGraphInputs(input),
    operations: [new GPURasterFractionalZonalDistributionOperation(props)],
    outputs: ['means', 'populationVariances', 'validity', 'status']
  });
  const exact = getExactFractionalDistributionMoments(values, weights);
  expect(getFloat32Word(exact.mean)).toBe(0);
  expect(getFloat32Word(rows['means'][0])).toBe(0);
  expect(rows['populationVariances'][0]).toBe(exact.populationVariance);
  expect(rows['validity']).toEqual(Uint32Array.of(1));
  expect(rows['status']).toEqual(Uint32Array.of(0));
}, 120000);

it('reports a lost centered variance residual through the packed and named status', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {values, weights} = FRACTIONAL_CENTERED_VARIANCE_LIMIT_CASE;
  const input = createUnitDistributionInput(Float32Array.from(values), Float32Array.of(0.5));
  input.observationWeights = Float32Array.from(weights);
  const exact = getExactFractionalDistributionMoments(values, weights);
  expect(exact.populationVariance).toBe(2 ** -48);
  const rows = await runOperationGraph(device, {
    inputs: getDistributionGraphInputs(input),
    operations: [
      new GPURasterFractionalZonalDistributionOperation({
        ...DISTRIBUTION_PROPS,
        grid: makeGPURasterMetadata({width: values.length, height: 1}),
        probabilityCount: 1,
        output: {
          ...DISTRIBUTION_PROPS.output,
          zoneStatus: {nonFiniteResult: 'nonFiniteResult'}
        }
      })
    ],
    outputs: ['populationVariances', 'status', 'validity', 'nonFiniteResult']
  });
  expect(rows['populationVariances'][0]).toBeNaN();
  expect(rows['status']).toEqual(Uint32Array.of(STATUS.NON_FINITE_RESULT));
  expect(rows['validity']).toEqual(Uint32Array.of(0));
  expect(rows['nonFiniteResult']).toEqual(Uint32Array.of(1));
});

it.each(['exactextract', 'inverse-cdf'] as const)(
  'sorts through the tiny-weight maximum at q = 1 for %s',
  async quantileMethod => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const values = Float32Array.of(2, 0, 1);
    const weights = Float32Array.of(2 ** -26, 1, 2 ** -26);
    const input = createUnitDistributionInput(values, Float32Array.of(0, 0.5, 1));
    input.observationWeights = weights;
    const [minimum, maximum] = getSortedFractionalEndpoints(values, weights);
    const expected = Float32Array.of(minimum, quantileMethod === 'exactextract' ? 0.5 : 0, maximum);
    const props = {
      ...DISTRIBUTION_PROPS,
      probabilityCount: input.probabilities.length,
      quantileMethod
    };
    for (const Operation of [
      GPURasterFractionalZonalDistributionOperation,
      CPURasterFractionalZonalDistributionOperation
    ]) {
      const rows = await runOperationGraph(device, {
        inputs: getDistributionGraphInputs(input),
        operations: [new Operation(props)],
        outputs: ['quantiles', 'quantileValidity']
      });
      expect(rows['quantiles']).toEqual(expected);
      expect(rows['quantileValidity']).toEqual(Uint32Array.of(1, 1, 1));
    }
  }
);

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
  // Exact recovery publishes the subnormal mean as a word. Test the actual GPU bytes.
  const meanReadback = rows['means'];
  const meanWord = new Uint32Array(meanReadback.buffer, meanReadback.byteOffset, 1)[0];
  expect(meanWord).toBe(fixture.mean === 2 ** -138 ? 0x00000800 : getFloat32Word(fixture.mean));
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
