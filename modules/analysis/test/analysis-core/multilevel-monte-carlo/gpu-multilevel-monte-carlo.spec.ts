// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {readPackedBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  getGPUMultilevelMonteCarloParameterValues,
  GPUMultilevelMonteCarlo,
  type GPUMultilevelMonteCarloParameterOptions,
  type GPUMultilevelMonteCarloProps
} from '../../../src/analysis-core/multilevel-monte-carlo/index';
import {
  createInputBuffer,
  createOutputBuffer,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  computeMonteCarloReference,
  drawSign,
  summarizeSamples
} from './multilevel-monte-carlo-oracle';

const SENTINEL = 0xdeadbeef;
const OFFSET_BYTES = Uint32Array.BYTES_PER_ELEMENT;

function createRun(
  device: Device,
  settings: Pick<
    GPUMultilevelMonteCarloProps,
    'method' | 'levelCount' | 'pilotSampleCount' | 'maximumSampleCount' | 'modelWGSL'
  >,
  onTestFinished: (cleanup: () => void) => void,
  modelParameterCount = 0
) {
  const graph = new GPUCommandGraph(device);
  const resources: {destroy(): void}[] = [];
  onTestFinished(() => {
    for (const resource of resources.reverse()) resource.destroy();
  });
  function track<Resource extends {destroy(): void}>(resource: Resource): Resource {
    resources.push(resource);
    return resource;
  }
  function importBuffer(name: string, buffer: Buffer) {
    return graph.importBuffer(
      {id: name, byteLength: buffer.byteLength, usage: buffer.usage},
      buffer
    );
  }
  const termCount = settings.method === 'control-variate' ? 1 : settings.levelCount;
  const parameterWordCount = 4 + settings.levelCount;
  const parameterBuffer = track(createInputBuffer(device, new Uint32Array(parameterWordCount + 1)));
  const modelBuffer = modelParameterCount
    ? track(createInputBuffer(device, new Float32Array(modelParameterCount + 1).fill(1234)))
    : undefined;
  const parameters = graph.createDataView(importBuffer('settings', parameterBuffer), {
    format: 'uint32',
    length: parameterWordCount,
    byteOffset: OFFSET_BYTES
  });
  const modelParameters =
    modelBuffer &&
    graph.createDataView(importBuffer('model-parameters', modelBuffer), {
      format: 'float32',
      length: modelParameterCount,
      byteOffset: OFFSET_BYTES
    });
  function port<Format extends 'float32' | 'uint32'>(name: string, format: Format, length: number) {
    const buffer = track(createOutputBuffer(device, length + 2));
    buffer.write(new Uint32Array(length + 2).fill(SENTINEL));
    const view = graph.createDataView(importBuffer(name, buffer), {
      format,
      length,
      byteOffset: OFFSET_BYTES
    });
    return {
      view,
      async read() {
        return Array.from(await readPackedBuffer(buffer, OFFSET_BYTES, format, length));
      },
      async checkPadding() {
        const words = await readPackedBuffer(buffer, 0, 'uint32', length + 2);
        expect([words[0], words[length + 1]]).toEqual([SENTINEL, SENTINEL]);
      }
    };
  }
  const mean = port('mean', 'float32', termCount);
  const variance = port('variance', 'float32', termCount);
  const pilotVariance = port('pilot-variance', 'float32', termCount);
  const sampleCount = port('sample-count', 'uint32', termCount);
  const estimate = port('estimate', 'float32', 1);
  const estimatedMSE = port('estimated-mse', 'float32', 1);
  const estimatedCost = port('estimated-cost', 'float32', 1);
  const controlCoefficient = port('coefficient', 'float32', 1);
  const validity = port('validity', 'uint32', 1);
  const approximation = port('approximation', 'uint32', 1);
  const invalidCount = port('invalid-count', 'uint32', 1);
  graph.add(
    new GPUMultilevelMonteCarlo({
      ...settings,
      parameters,
      modelParameters,
      output: {
        mean: mean.view,
        variance: variance.view,
        pilotVariance: pilotVariance.view,
        sampleCount: sampleCount.view,
        estimate: estimate.view,
        estimatedMSE: estimatedMSE.view,
        estimatedCost: estimatedCost.view,
        controlCoefficient: controlCoefficient.view,
        validity: validity.view,
        status: {approximation: approximation.view, invalidCount: invalidCount.view}
      }
    })
  );
  const compiled = track(graph.compile());
  return {
    async submit(options: GPUMultilevelMonteCarloParameterOptions, modelValues?: Float32Array) {
      parameterBuffer.write(getGPUMultilevelMonteCarloParameterValues(options), OFFSET_BYTES);
      if (modelValues) modelBuffer?.write(modelValues, OFFSET_BYTES);
      submitGraph(device, compiled);
      return {
        mean: await mean.read(),
        variance: await variance.read(),
        pilotVariance: await pilotVariance.read(),
        sampleCount: await sampleCount.read(),
        estimate: (await estimate.read())[0],
        estimatedMSE: (await estimatedMSE.read())[0],
        estimatedCost: (await estimatedCost.read())[0],
        controlCoefficient: (await controlCoefficient.read())[0],
        validity: (await validity.read())[0],
        approximation: (await approximation.read())[0],
        invalidCount: (await invalidCount.read())[0]
      };
    },
    async checkPadding() {
      for (const output of [
        mean,
        variance,
        pilotVariance,
        sampleCount,
        estimate,
        estimatedMSE,
        estimatedCost,
        controlCoefficient,
        validity,
        approximation,
        invalidCount
      ]) {
        await output.checkPadding();
      }
    }
  };
}

function expectReference(
  actual: Awaited<ReturnType<ReturnType<typeof createRun>['submit']>>,
  expected: ReturnType<typeof computeMonteCarloReference>
): void {
  // Absolute tolerances for the two-pass float64 reference versus the WGSL float32 tree.
  for (const column of ['mean', 'variance', 'pilotVariance'] as const) {
    expect(actual[column]).toHaveLength(expected[column].length);
    for (const [index, value] of expected[column].entries()) {
      expect(Math.abs(actual[column][index] - value)).toBeLessThan(0.00002);
    }
  }
  expect(actual.sampleCount).toEqual(expected.sampleCount);
  expect(actual.estimatedCost).toBe(expected.estimatedCost);
  expect(Math.abs(actual.estimate - expected.estimate)).toBeLessThan(0.00002);
  expect(Math.abs(actual.estimatedMSE - expected.estimatedMSE)).toBeLessThan(0.000002);
  expect(Math.abs(actual.controlCoefficient - expected.controlCoefficient)).toBeLessThan(0.00002);
  expect([actual.validity, actual.approximation, actual.invalidCount]).toEqual([1, 1, 0]);
}

it('matches independent coupled term moments, reallocates after a cap, and estimates a known finest mean', async ({
  onTestFinished
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const modelWGSL = /* wgsl */ `
fn evaluateMonteCarloModel(level: u32, key: MultilevelMonteCarloKey) -> f32 {
  let word = counterRandomUint32(multilevelMonteCarloRandomKey(key, 9u, 0u));
  let signValue = select(-1.0, 1.0, word >= 0x80000000u);
  if (level == 0u) { return 2.0 + 4.0 * signValue; }
  if (level == 1u) { return 5.0 + 5.0 * signValue; }
  return 8.0 + 5.0 * signValue;
}
`;
  const pilotSampleCount = 131;
  const maximumSampleCount = 6201;
  const seed = 0xf2345678;
  const scenarioOffset = 80;
  const costs = [1, 8, 16];
  const model = (level: number, scenario: number, index: number) =>
    [2, 5, 8][level] + [4, 5, 5][level] * drawSign(seed, scenario, index, 0);
  const coarsePilot = Array.from({length: pilotSampleCount}, (_, index) =>
    model(0, scenarioOffset, index)
  );
  const correctionPilot = Array.from(
    {length: pilotSampleCount},
    (_, index) => model(1, scenarioOffset + 2, index) - model(0, scenarioOffset + 2, index)
  );
  // After term 0 hits the cap the continuous optimum for term 1 is 720.5, away from a tie.
  const targetMSE = Math.fround(
    summarizeSamples(coarsePilot).variance / maximumSampleCount +
      summarizeSamples(correctionPilot).variance / 720.5
  );
  const expected = computeMonteCarloReference({
    pilotSampleCount,
    maximumSampleCount,
    model,
    costs,
    targetMSE,
    scenarioOffset
  });
  expect(expected.sampleCount).toEqual([maximumSampleCount, 721, 2]);
  const run = createRun(
    device,
    {levelCount: 3, pilotSampleCount, maximumSampleCount, modelWGSL},
    onTestFinished
  );
  const result = await run.submit({seed, scenarioOffset, targetMSE, costs});
  expectReference(result, expected);
  expect(result.mean[2]).toBe(3);
  expect(result.variance[2]).toBe(0);
  expect(Math.abs(result.estimate - 8)).toBeLessThan(0.35);
  // True variance for P2 = 8 + 5Z is 25. Use the actual multilevel counts to compare plain
  // fine-model MC at equal analytic sampling MSE, including pilot cost in the multilevel total.
  const analyticMSE = 16 / result.sampleCount[0] + 1 / result.sampleCount[1];
  expect(result.estimatedCost).toBeLessThan(16 * Math.ceil(25 / analyticMSE));
  const lowerGoal = Math.fround(1e-7);
  const capped = await run.submit({seed, scenarioOffset, targetMSE: lowerGoal, costs});
  expectReference(
    capped,
    computeMonteCarloReference({
      pilotSampleCount,
      maximumSampleCount,
      model,
      costs,
      targetMSE: lowerGoal,
      scenarioOffset
    })
  );
  expect(capped.sampleCount).toEqual([maximumSampleCount, maximumSampleCount, 2]);
  expect(capped.estimatedMSE).toBeGreaterThan(lowerGoal);
  await run.checkPadding();
});

it('fits a signed control, falls back for zero coarse variance, and clears failures on the same graph', async ({
  onTestFinished
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const modelWGSL = /* wgsl */ `
fn evaluateMonteCarloModel(level: u32, key: MultilevelMonteCarloKey) -> f32 {
  let word = counterRandomUint32(multilevelMonteCarloRandomKey(key, 9u, 0u));
  let signValue = select(-1.0, 1.0, word >= 0x80000000u);
  let failureMode = readMultilevelMonteCarloModelParameter(1u);
  if (level == 0u) {
    return 3.0 + readMultilevelMonteCarloModelParameter(0u) * signValue;
  }
  if ((key.sampleIndex == 0u &&
      ((failureMode == 1.0 && key.scenario % 2u == 1u) ||
       (failureMode == 2.0 && key.scenario % 2u == 0u))) ||
      (failureMode == 3.0 && key.scenario % 2u == 0u && key.sampleIndex == 36u)) {
    return getNaN();
  }
  let residualWord = counterRandomUint32(multilevelMonteCarloRandomKey(key, 9u, 1u));
  let residualSign = select(-1.0, 1.0, residualWord >= 0x80000000u);
  return 7.0 - 2.0 * signValue +
    readMultilevelMonteCarloModelParameter(2u) * residualSign;
}
`;
  const pilotSampleCount = 73;
  const maximumSampleCount = 31;
  const seed = 61420;
  const scenarioOffset = 144;
  const costs = [1, 9];
  const coarseMean = 3;
  const settings = {seed, scenarioOffset, targetMSE: 0.1, costs, coarseMean};
  const model = (level: number, scenario: number, index: number) => {
    const signValue = drawSign(seed, scenario, index, 0);
    return level === 0 ? 3 + signValue : 7 - 2 * signValue;
  };
  const reference = {
    model,
    costs,
    pilotSampleCount,
    maximumSampleCount,
    scenarioOffset,
    coarseMean
  };
  const run = createRun(
    device,
    {method: 'control-variate', levelCount: 2, pilotSampleCount, maximumSampleCount, modelWGSL},
    onTestFinished,
    3
  );
  const perfect = await run.submit(settings, Float32Array.of(1, 0, 0));
  expectReference(perfect, computeMonteCarloReference({...reference, targetMSE: 0.1}));
  expect(perfect.controlCoefficient).toBeCloseTo(-2, 5);
  expect(perfect.estimate).toBeCloseTo(7, 5);
  expect(perfect.estimatedMSE).toBeCloseTo(0, 7);
  expect(perfect.sampleCount).toEqual([2]);

  const failedOutput = {
    mean: [NaN],
    variance: [NaN],
    pilotVariance: [NaN],
    sampleCount: [0],
    estimate: NaN,
    estimatedMSE: NaN,
    estimatedCost: NaN,
    controlCoefficient: NaN,
    validity: 0,
    approximation: 0,
    invalidCount: 0
  };
  const productionFailure = await run.submit(settings, Float32Array.of(1, 1, 0));
  expect(productionFailure).toEqual({
    ...failedOutput,
    invalidCount: 1,
    sampleCount: [2],
    estimatedCost: 750,
    pilotVariance: perfect.pilotVariance,
    controlCoefficient: perfect.controlCoefficient
  });
  expect(await run.submit(settings, Float32Array.of(1, 0, 0))).toEqual(perfect);
  for (const failureMode of [2, 3]) {
    const pilotFailure = await run.submit(settings, Float32Array.of(1, failureMode, 0));
    expect(pilotFailure).toEqual({...failedOutput, invalidCount: 1, estimatedCost: 730});
    expect(await run.submit(settings, Float32Array.of(1, 0, 0))).toEqual(perfect);
  }
  const missingMean = await run.submit(
    {...settings, coarseMean: undefined},
    Float32Array.of(1, 0, 0)
  );
  expect(missingMean).toEqual(failedOutput);

  const firstValidationPath = Math.floor(pilotSampleCount / 2);
  const finePilot = Array.from({length: pilotSampleCount - firstValidationPath}, (_, index) =>
    model(1, scenarioOffset, firstValidationPath + index)
  );
  const targetMSE = Math.fround(summarizeSamples(finePilot).variance / 19.5);
  const constantCoarse = await run.submit({...settings, targetMSE}, Float32Array.of(0, 0, 0));
  expectReference(
    constantCoarse,
    computeMonteCarloReference({
      ...reference,
      targetMSE,
      model: (level, scenario, index) => (level === 0 ? coarseMean : model(level, scenario, index))
    })
  );
  expect(constantCoarse.controlCoefficient).toBe(0);
  expect(constantCoarse.sampleCount).toEqual([20]);
  const noisyModel = (level: number, scenario: number, index: number) =>
    model(level, scenario, index) + (level === 0 ? 0 : drawSign(seed, scenario, index, 1));
  const noisyReference = {...reference, model: noisyModel};
  const residualVariance = computeMonteCarloReference({
    ...noisyReference,
    targetMSE: settings.targetMSE
  }).pilotVariance[0];
  const noisyGoal = Math.fround(residualVariance / 24.5);
  const noisy = await run.submit({...settings, targetMSE: noisyGoal}, Float32Array.of(1, 0, 1));
  expectReference(noisy, computeMonteCarloReference({...noisyReference, targetMSE: noisyGoal}));
  expect(noisy.sampleCount).toEqual([25]);
  expect(noisy.variance[0]).toBeGreaterThan(0);
  expect(await run.submit(settings, Float32Array.of(1, 0, 0))).toEqual(perfect);
  await run.checkPadding();
});

for (const fixture of [
  {
    title: 'two matching pairs cannot fit their own control',
    pilotSampleCount: 2,
    targetMSE: 0.019,
    coefficient: 0,
    pilotVariance: 2,
    sampleCount: 106,
    fineWGSL: 'return select(residual, coarse, key.scenario % 2u == 0u);',
    fine: (scenario: number, _index: number, coarse: number, residual: number) =>
      scenario % 2 === 0 ? coarse : residual
  },
  {
    title: 'held-out pairs expose the variance of an accidentally well-fitted control',
    pilotSampleCount: 4,
    targetMSE: 0.09,
    coefficient: 1,
    pilotVariance: 8,
    sampleCount: 89,
    fineWGSL: 'return select(-coarse, coarse, key.scenario % 2u == 0u && key.sampleIndex < 2u);',
    fine: (scenario: number, index: number, coarse: number, _residual: number) =>
      scenario % 2 === 0 && index < 2 ? coarse : -coarse
  },
  {
    title: 'equiprobable large payoffs retain unit residuals',
    pilotSampleCount: 8,
    targetMSE: 0.01,
    coefficient: 8192,
    pilotVariance: 4 / 3,
    sampleCount: 134,
    fineWGSL: 'return 8192.0 * coarse + residual;',
    fine: (_scenario: number, _index: number, coarse: number, residual: number) =>
      8192 * coarse + residual
  }
]) {
  it(fixture.title, async ({onTestFinished}) => {
    const {pilotSampleCount, targetMSE, coefficient, pilotVariance, sampleCount, fineWGSL, fine} =
      fixture;
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const costs = [1, 9];
    const coarseMean = 0;
    const scenarioOffset = 80;
    const maximumSampleCount = 200;
    // Fixed paths give exact fitting and validation cases independent of the Philox seed.
    const model = (level: number, scenario: number, index: number) => {
      const coarse = (index & 1) !== 0 ? 1 : -1;
      const residual = (index & 2) !== 0 ? 1 : -1;
      return level === 0 ? coarse : fine(scenario, index, coarse, residual);
    };
    const modelWGSL = /* wgsl */ `
fn evaluateMonteCarloModel(level: u32, key: MultilevelMonteCarloKey) -> f32 {
  let coarse = select(-1.0, 1.0, (key.sampleIndex & 1u) != 0u);
  if (level == 0u) { return coarse; }
  let residual = select(-1.0, 1.0, (key.sampleIndex & 2u) != 0u);
  ${fineWGSL}
}
`;
    const run = createRun(
      device,
      {method: 'control-variate', levelCount: 2, pilotSampleCount, maximumSampleCount, modelWGSL},
      onTestFinished
    );
    const packedGoal = Math.fround(targetMSE);
    const result = await run.submit({
      seed: 0,
      scenarioOffset,
      targetMSE: packedGoal,
      costs,
      coarseMean
    });
    expectReference(
      result,
      computeMonteCarloReference({
        model,
        scenarioOffset,
        pilotSampleCount,
        maximumSampleCount,
        targetMSE: packedGoal,
        costs,
        coarseMean
      })
    );
    expect(result.controlCoefficient).toBe(coefficient);
    expect(result.pilotVariance[0]).toBeCloseTo(pilotVariance, 6);
    expect(result.sampleCount).toEqual([sampleCount]);
  });
}

it('allocates ten cheap paths when the expensive term is already at the minimum', async ({
  onTestFinished
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const modelWGSL = /* wgsl */ `
fn evaluateMonteCarloModel(level: u32, key: MultilevelMonteCarloKey) -> f32 {
  let value = select(0.0, 1.4142135381698608, (key.sampleIndex & 1u) != 0u);
  return f32(level + 1u) * value;
}
`;
  const pilotSampleCount = 2;
  const maximumSampleCount = 500;
  const costs = [1, 9999];
  const targetMSE = Math.fround(0.6);
  const model = (level: number, _scenario: number, index: number) =>
    (level + 1) * (index % 2) * Math.fround(Math.SQRT2);
  const run = createRun(
    device,
    {levelCount: 2, pilotSampleCount, maximumSampleCount, modelWGSL},
    onTestFinished
  );
  const result = await run.submit({seed: 0, targetMSE, costs});
  expectReference(
    result,
    computeMonteCarloReference({
      model,
      costs,
      pilotSampleCount,
      maximumSampleCount,
      targetMSE,
      scenarioOffset: 0
    })
  );
  expect(result.sampleCount).toEqual([10, 2]);
  expect(result.estimatedMSE).toBeLessThanOrEqual(targetMSE);
});

it('preserves a representable low-order payoff through subtraction and telescoping', async ({
  onTestFinished
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const modelWGSL = /* wgsl */ `
fn evaluateMonteCarloModel(level: u32, key: MultilevelMonteCarloKey) -> f32 {
  return select(1.0, 1.0 / 67108864.0, level == 1u);
}
`;
  const run = createRun(
    device,
    {levelCount: 2, pilotSampleCount: 65, maximumSampleCount: 130, modelWGSL},
    onTestFinished
  );
  const result = await run.submit({seed: 0, targetMSE: 0.01, costs: [1, 9]});
  expect(result.mean).toEqual([1, -1]);
  expect(result.estimate).toBe(2 ** -26);
  expect(result.estimatedMSE).toBe(0);
  expect(result.validity).toBe(1);
});
