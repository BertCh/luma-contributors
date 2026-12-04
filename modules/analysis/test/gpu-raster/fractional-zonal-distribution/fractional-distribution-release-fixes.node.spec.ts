// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {GPURasterFractionalZonalDistribution} from '../../../src/raster-analysis/gpu-raster-fractional-zonal-distribution';
import {makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid/index';
import {
  computeRasterFractionalZonalDistributionOnCPU,
  CPURasterFractionalZonalDistributionOperation,
  type CPURasterFractionalZonalDistributionInput
} from '../../../src/raster-analysis/raster-zonal-statistics/cpu-raster-fractional-zonal-distribution-operation';
import {
  GPURasterFractionalZonalDistributionOperation,
  type RasterFractionalZonalDistributionOperationProps
} from '../../../src/raster-analysis/raster-zonal-statistics/gpu-raster-fractional-zonal-distribution-operation';
import {useCPUExecutorTestHooks} from '../../gpu-spatial-analysis/segment-intersection/cpu-executor-test-hooks';
import {
  createCPUGraphMemory,
  executeCommandNodesOnCPU
} from '../../gpu-spatial-analysis/segment-intersection/wgsl-graph-executor';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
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

useCPUExecutorTestHooks();

function executeDistribution(
  input: CPURasterFractionalZonalDistributionInput,
  quantileMethod?: RasterFractionalZonalDistributionOperationProps['quantileMethod']
) {
  const operation = new GPURasterFractionalZonalDistributionOperation({
    ...DISTRIBUTION_PROPS,
    grid: makeGPURasterMetadata({width: input.input.values.length, height: 1}),
    probabilityCount: input.probabilities.length,
    quantileMethod
  });
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    recordWGSLKernelNodes(graph);
    const memory = createCPUGraphMemory();
    const inputViews = Object.fromEntries(
      Object.entries(getDistributionGraphInputs(input)).map(([name, {format, values}]) => {
        const view = createTransientView(graph, name, format, values.length);
        memory.write(view, values);
        return [name, view];
      })
    );
    const outputViews = Object.fromEntries(
      Object.entries(operation.outputs).map(([name, {format, length}]) => [
        name,
        createTransientView(graph, name, format, length)
      ])
    );
    const contributor = operation.createContributor(
      port => (inputViews[port] ?? outputViews[port]) as never
    );
    if (!(contributor instanceof GPURasterFractionalZonalDistribution)) {
      throw new Error('Expected the fractional zonal distribution contributor');
    }
    const nodes = contributor.getCommandNodes(graph);
    // The upstream radius-zero band canonicalizer uses a workgroup barrier. For this
    // uncalibrated float32 fixture, seed its outputs and run from the distribution reset.
    const gather = getWGSLKernelNodeRecord(graph, `${contributor.id}-gather`)!;
    const bandViews = Object.fromEntries(
      gather.bindings.map(binding => [binding.name, binding.view])
    );
    memory.write(bandViews['values'], input.input.values);
    memory.write(bandViews['validity'], input.input.validity!);
    executeCommandNodesOnCPU(
      nodes.slice(nodes.findIndex(node => node.id === `${contributor.id}-reset`)),
      memory
    );
    return Object.fromEntries(
      Object.entries(outputViews).map(([name, view]) => [name, Array.from(memory.readUint32(view))])
    );
  } finally {
    operation.destroy();
    device.destroy();
  }
}

// All published words, captured from the pre-fix WGSL and verified against bed78b077.
it.each([
  {
    name: 'asymmetric weighted coverage',
    values: [7.25, -3, 1.5, 2.75],
    weights: [0.25, 4, 0.75, 2],
    fractions: [0.625, 1, 0.5, 0.875],
    validity: [1, 1, 1, 1],
    before: [
      3210729280, 1091059712, 1099227804, 1073959751, 1086914560, 1100599808, 1077936128,
      1077936128, 3225419776, 3203262416, 1088946176, 1, 1, 1, 1, 0
    ]
  },
  {
    name: 'symmetric repeated values',
    values: [2.5, -2.5, -2.5, 2.5],
    weights: [1, 1, 1, 1],
    fractions: [1, 1, 1, 1],
    validity: [1, 1, 1, 1],
    before: [
      0, 1086849024, 1090868565, 1082130432, 1082130432, 1082130432, 1082130432, 1082130432,
      3223322624, 3206964838, 1075838976, 1, 1, 1, 1, 0
    ]
  },
  {
    name: 'constant values',
    values: [5, 5, 5],
    weights: [7, 1.25, 4],
    fractions: [1, 0.375, 0.75],
    validity: [1, 1, 1],
    before: [
      1084227584, 0, 0, 1072755599, 1093107712, 1114169600, 1074266112, 1074266112, 1084227584,
      1084227584, 1084227584, 1, 1, 1, 1, 0
    ]
  },
  {
    name: 'zero weight and nodata',
    values: [8, -9, 2.5, 4, 7],
    weights: [1, 2, 6, 0, 5],
    fractions: [1, 0.75, 1, 0.75, 1],
    validity: [1, 0, 1, 1, 1],
    before: [
      1083878058, 1085305288, 1092283717, 1075094825, 1094713344, 1115160576, 1083179008,
      1081081856, 1075838976, 1083914245, 1090519040, 1, 1, 1, 1, 0
    ]
  }
])('preserves ordinary output words for $name', ({
  values,
  weights,
  fractions,
  validity,
  before
}) => {
  const input = createUnitDistributionInput(Float32Array.from(values), Float32Array.of(0, 0.37, 1));
  input.observationWeights = Float32Array.from(weights);
  input.coverage.fractions = Float32Array.from(fractions);
  input.input.validity = Uint32Array.from(validity);
  expect(Object.values(executeDistribution(input)).flat()).toEqual(before);
});

it.each(FRACTIONAL_FIRST_MOMENT_CASES)('recovers the exact first moment for $name', fixture => {
  const input = createUnitDistributionInput(
    Float32Array.from(fixture.values),
    Float32Array.of(0.5)
  );
  input.observationWeights = Float32Array.from(fixture.weights);
  const exact = getExactFractionalDistributionMoments(fixture.values, fixture.weights);
  const cpu = computeRasterFractionalZonalDistributionOnCPU(input, {
    grid: makeGPURasterMetadata({width: fixture.values.length, height: 1}),
    zoneCount: 1
  });
  expect(getFloat32Word(cpu.mean[0])).toBe(getFloat32Word(exact.mean));
  const actual = executeDistribution(input);
  expect(actual['mean']).toEqual([getFloat32Word(exact.mean)]);
  expect(actual['validity']).toEqual([1]);
  expect(actual['status']).toEqual([0]);
  for (const field of ['populationVariance', 'sampleVariance'] as const) {
    const variance = new Float32Array(Uint32Array.from(actual[field]).buffer)[0];
    // The first moment is exact before rounding. The second moment still has f32 intermediates.
    expect(Math.abs(variance - exact[field])).toBeLessThanOrEqual(exact[field] * 2 ** -21);
    expect(cpu[field][0]).toBe(exact[field]);
  }
});

it('pins the cutoff and exactly balanced mean words in the binary-rational oracle', () => {
  const means = FRACTIONAL_FIRST_MOMENT_CASES.map(({values, weights}) =>
    getFloat32Word(getExactFractionalDistributionMoments(values, weights).mean)
  );
  expect(means).toEqual([
    getFloat32Word(-(2 ** -70)),
    getFloat32Word(-(2 ** -72) / (1 + 2 ** -20)),
    getFloat32Word(2 ** -70),
    0,
    getFloat32Word(2 ** -40 / 3),
    0x01aaaaab,
    getFloat32Word(1),
    0,
    0
  ]);
});

it('the striped balance fixture has exactly zero mean despite the float32 summation bias', () => {
  const {values, weights, width, height} = createBalancedStripeFixture();
  const exact = getExactFractionalDistributionMoments(values, weights);
  expect(getFloat32Word(exact.mean)).toBe(0);
  // Mirror one stripe with explicit f32 rounding. Tree reduction repeats the same
  // ratio across the 256 identical stripes, so the ordinary error is 2^-19.
  let weightSum = 0;
  let centeredSum = 0;
  for (let row = 0; row < height; row++) {
    const cell = row * width;
    weightSum = Math.fround(weightSum + weights[cell]);
    centeredSum = Math.fround(centeredSum + weights[cell] * (values[cell] + 1));
  }
  expect(Math.fround(centeredSum / weightSum) - 1).toBe(2 ** -19);
});

it('reports the GPU precision limit when distinct observations collapse at the recovered mean', () => {
  const {values, weights} = FRACTIONAL_CENTERED_VARIANCE_LIMIT_CASE;
  const exact = getExactFractionalDistributionMoments(values, weights);
  expect(exact.populationVariance).toBe(2 ** -48);
  const input = createUnitDistributionInput(Float32Array.from(values), Float32Array.of(0.5));
  input.observationWeights = Float32Array.from(weights);
  const actual = executeDistribution(input);
  expect(actual['status']).toEqual([16]);
  expect(actual['validity']).toEqual([0]);
  expect(actual['quantileValidity']).toEqual([0]);
  expect(new Float32Array(Uint32Array.from(actual['populationVariance']).buffer)[0]).toBeNaN();
});

it.each([
  'exactextract',
  'inverse-cdf'
] as const)('returns the recorded maximum for %s when cumulative weight rounds early', quantileMethod => {
  for (const smallWeight of [2 ** -26, 2 ** -55]) {
    const values = Float32Array.of(2, 0, 1);
    const input = createUnitDistributionInput(values, Float32Array.of(0, 0.5, 1));
    const observationWeights = Float32Array.of(smallWeight, 1, smallWeight);
    input.observationWeights = observationWeights;
    const [minimum, maximum] = getSortedFractionalEndpoints(values, observationWeights);
    const expected = [minimum, quantileMethod === 'exactextract' ? 0.5 : 0, maximum];
    const options = {
      grid: makeGPURasterMetadata({width: 3, height: 1}),
      zoneCount: 1,
      quantileMethod
    };
    const cpu = computeRasterFractionalZonalDistributionOnCPU(input, options);
    expect(cpu.quantiles).toEqual(Float32Array.from(expected));
    expect(cpu.quantileValidity).toEqual(Uint32Array.of(1, 1, 1));
    const actual = executeDistribution(input, quantileMethod);
    expect(actual['quantiles']).toEqual(expected.map(getFloat32Word));
    expect(actual['quantileValidity']).toEqual([1, 1, 1]);
  }
});

it.each([
  {route: 'CPU', Operation: CPURasterFractionalZonalDistributionOperation},
  {route: 'GPU', Operation: GPURasterFractionalZonalDistributionOperation}
])('preflights named diagnostic graph values for the $route operation', ({Operation}) => {
  type ZoneStatus = NonNullable<
    RasterFractionalZonalDistributionOperationProps['output']['zoneStatus']
  >;
  const prepare = (zoneStatus: ZoneStatus) =>
    new Operation({...DISTRIBUTION_PROPS, output: {...DISTRIBUTION_PROPS.output, zoneStatus}});
  expect(() => prepare({complete: 'unsupported'} as ZoneStatus)).toThrow(
    /^distribution output\.zoneStatus\.complete must be one of/
  );
  expect(() => prepare({invalidInput: ''})).toThrow(
    /^distribution outputs\.zoneStatus\.invalidInput\.value must be a non-empty graph value name/
  );
  expect(() => prepare({invalidInput: 'status'})).toThrow(
    /^distribution outputs\.zoneStatus\.invalidInput must name a graph value \("status"\) that no other port uses/
  );
});

it.each(FRACTIONAL_MOMENT_RANGE_CASES)('$name in the production kernels', fixture => {
  const input = createUnitDistributionInput(
    Float32Array.from(fixture.values),
    Float32Array.of(0.5)
  );
  input.observationWeights = Float32Array.from(fixture.weights);
  const cpu = computeRasterFractionalZonalDistributionOnCPU(input, {
    grid: makeGPURasterMetadata({width: fixture.values.length, height: 1}),
    zoneCount: 1
  });
  const actual = executeDistribution(input);
  for (const port of ['mean', 'populationVariance', 'sampleVariance'] as const) {
    expect(cpu[port][0], port).toBe(fixture[port]);
    expect(actual[port], port).toEqual(
      Array.from(new Uint32Array(Float32Array.of(fixture[port]).buffer))
    );
  }
  expect(actual['validity']).toEqual([1]);
  expect(actual['status']).toEqual([0]);
});

// Round-3 regression (Y2 review item 1): the weights on the two negative observations sum exactly
// to the weight on the positive one, so base bed78b077 and the CPU twin publish an exact zero mean.
it('publishes the exact zero mean of a balanced zone with one negligible observation', () => {
  const input = createUnitDistributionInput(
    Float32Array.of(-5 / 1024, -5 / 1024, 0, 5 / 1024),
    Float32Array.of(0.5)
  );
  input.observationWeights = Float32Array.of(1, 1 - 2 ** -23, 2 ** -120, 2 - 2 ** -23);
  const cpu = computeRasterFractionalZonalDistributionOnCPU(input, {
    grid: makeGPURasterMetadata({width: 4, height: 1}),
    zoneCount: 1
  });
  const actual = executeDistribution(input);
  expect(cpu.mean[0]).toBe(0);
  expect(actual['mean']).toEqual([0]);
  expect(actual['validity']).toEqual([1]);
  expect(actual['status']).toEqual([0]);
});

// Round-4 regression (Z1 review item 2): the mean arithmetic is base bed78b077 again, which
// reconstructs the anchor exactly; the opposite endpoint contributions cancel to an exact zero.
it('publishes the exact zero mean of a symmetric three-cell zone', () => {
  const words = Uint32Array.of(0x12f03e5a, 0x2c7caaea, 0x2cf313e1);
  const [value, endpointWeight, centreWeight] = new Float32Array(words.buffer);
  const input = createUnitDistributionInput(
    Float32Array.of(-value, 0, value),
    Float32Array.of(0.5)
  );
  input.observationWeights = Float32Array.of(endpointWeight, centreWeight, endpointWeight);
  const actual = executeDistribution(input);
  expect(actual['mean']).toEqual([0]);
  expect(actual['validity']).toEqual([1]);
  expect(actual['status']).toEqual([0]);
});

it.each([
  {smallWeight: 2 ** -54, secondValue: 1, sampleVariance: 0.5},
  {smallWeight: 3 * 2 ** -54, secondValue: 1, sampleVariance: 0.5},
  {smallWeight: 2 ** -120, secondValue: 2 ** -18, sampleVariance: 2 ** -37}
])('uses both observations at relative weight $smallWeight on the CPU', ({
  smallWeight,
  secondValue,
  sampleVariance
}) => {
  const input = createUnitDistributionInput(Float32Array.of(0, secondValue), Float32Array.of(0.5));
  input.observationWeights = Float32Array.of(1, smallWeight);
  const result = computeRasterFractionalZonalDistributionOnCPU(input, {
    grid: makeGPURasterMetadata({width: 2, height: 1}),
    zoneCount: 1
  });
  // For two distinct observations the reliability sample variance is (x1 - x2)^2 / 2.
  expect(result.sampleVariance[0]).toBe(sampleVariance);
  expect(result.validity[0]).toBe(1);
  expect(result.status[0]).toBe(0);
  expect(result.weightSum[0]).toBe(1);
  expect(result.squaredWeightSum[0]).toBe(1);
});

it.each([
  {weights: [1, 2 ** -54, 0], maximum: 1},
  {weights: [1, 0, 0], maximum: 0}
])('selects the inverse-CDF maximum over positive weights $weights', ({weights, maximum}) => {
  const input = createUnitDistributionInput(Float32Array.of(0, 1, 2), Float32Array.of(1));
  input.observationWeights = Float32Array.from(weights);
  const result = computeRasterFractionalZonalDistributionOnCPU(input, {
    grid: makeGPURasterMetadata({width: 3, height: 1}),
    zoneCount: 1,
    quantileMethod: 'inverse-cdf'
  });
  expect(result.quantiles[0]).toBe(maximum);
  expect(result.quantileValidity[0]).toBe(1);
});

it('uses the construction-time affine when the CPU operation executes', async () => {
  const affine: [number, number, number, number, number, number] = [2, 0, 0, 0, 3, 0];
  const operation = new CPURasterFractionalZonalDistributionOperation({
    ...DISTRIBUTION_PROPS,
    grid: {width: 2, height: 1, affine, pixelInterpretation: 'area'},
    cellAreas: undefined,
    parameters: undefined,
    probabilityCount: 1
  });
  affine[0] = 5;
  const input = createUnitDistributionInput(Float32Array.of(0, 1), Float32Array.of(0.5));
  const graphInputs = getDistributionGraphInputs(input);
  const inputs = Object.fromEntries(
    Object.entries(graphInputs).map(([name, {format, values}]) => [
      name,
      {
        format,
        length: values.length,
        chunks: [{values, length: values.length}],
        pack: () => values
      }
    ])
  );
  const result = await operation.execute({inputs});
  expect(result['coveredArea']).toEqual(Float32Array.of(12));
  expect(result['validArea']).toEqual(Float32Array.of(12));
});
