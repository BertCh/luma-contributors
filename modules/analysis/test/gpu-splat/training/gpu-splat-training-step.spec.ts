// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {getGPUAdamStepParameterValues} from '../../../src/analysis-core/kernels/adam-step-parameters';
import {
  GPUSplatTrainingStep,
  getGPUSplatTrainingStepWeightValues,
  type GPUSplatTrainingStepOutput
} from '../../../src/splat-analysis/training/index';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../../spatial-test-utils';
import {
  decodeReferenceSplats,
  differenceOptimizerWeights,
  differencePhysicalSplats,
  renderTrainingReference,
  type TrainingReferenceSplat
} from './splat-training-reference';

const BYTE_OFFSET = 12;
const LEARNING_RATE = 0.025;
const BETA1 = 0.5;
const BETA2 = 0.75;
const EPSILON = 0.02;

type TrainingFixtureOptions = {
  maximumTileSplats?: number;
  maximumIterations?: number;
  optimizerParameters?: Float32Array;
  packDepthAndLoss?: boolean;
};

function makeTrainingFixture(
  device: Device,
  width: number,
  height: number,
  supervision: Float32Array,
  weights: Float32Array,
  depths: Float32Array,
  {
    maximumTileSplats = depths.length,
    maximumIterations = 1,
    optimizerParameters = getGPUAdamStepParameterValues({
      learningRate: LEARNING_RATE,
      beta1: BETA1,
      beta2: BETA2,
      epsilon: EPSILON
    }),
    packDepthAndLoss = false
  }: TrainingFixtureOptions = {}
) {
  const fixture = makeSpatialFixture(device);
  const DEPTH_LOSS_OFFSET = 256;
  function uploadFloats(data: Float32Array) {
    const storage = fixture.view('float32', data, BYTE_OFFSET);
    return {...storage, read: () => readFloats(storage.buffer, BYTE_OFFSET)};
  }
  function uploadColors(data: Float32Array) {
    const storage = fixture.view('float32x3', data, BYTE_OFFSET);
    return {...storage, read: () => readFloats(storage.buffer, BYTE_OFFSET)};
  }
  function statusWord(initial = 0) {
    const storage = fixture.view('uint32', new Uint32Array([initial]), BYTE_OFFSET);
    return {...storage, read: async () => (await readIntegers(storage.buffer, BYTE_OFFSET))[0]};
  }
  const weightsStorage = uploadFloats(weights);
  let depthsStorage;
  let loss;
  if (packDepthAndLoss) {
    const words = new Float32Array(DEPTH_LOSS_OFFSET / 4 + 1);
    words.set(depths);
    words[DEPTH_LOSS_OFFSET / 4] = -13;
    const {buffer, view} = fixture.view('float32', words);
    depthsStorage = {
      buffer,
      view: fixture.graph.createDataView(view.buffer, {format: 'float32', length: depths.length})
    };
    loss = {
      buffer,
      view: fixture.graph.createDataView(view.buffer, {
        format: 'float32',
        length: 1,
        byteOffset: DEPTH_LOSS_OFFSET
      }),
      read: () => readFloats(buffer, DEPTH_LOSS_OFFSET)
    };
  } else {
    depthsStorage = uploadFloats(depths);
    loss = uploadFloats(new Float32Array([-13]));
  }
  const targetColors = uploadColors(supervision);
  const renderedColors = uploadColors(new Float32Array(supervision.length).fill(-13));
  const gradients = uploadFloats(new Float32Array(weights.length).fill(-13));
  const optimizerGradients = uploadFloats(new Float32Array(weights.length).fill(-13));
  const firstMoment = uploadFloats(new Float32Array(weights.length));
  const secondMoment = uploadFloats(new Float32Array(weights.length));
  const lossHistory = uploadFloats(new Float32Array(maximumIterations + 1).fill(-13));
  const complete = statusWord(9);
  const invalidCount = statusWord(9);
  const candidateOverflow = statusWord(9);
  const approximation = statusWord(9);
  const iterationCount = statusWord();
  const converged = statusWord();
  const iterationLimitReached = statusWord();
  const optimizerInvalidCount = statusWord();

  const output: GPUSplatTrainingStepOutput = {
    renderedColors: renderedColors.view,
    loss: loss.view,
    gradients: gradients.view,
    optimizerGradients: optimizerGradients.view,
    status: {
      complete: complete.view,
      invalidCount: invalidCount.view,
      candidateOverflow: candidateOverflow.view,
      approximation: approximation.view
    },
    optimizer: {
      weights: weightsStorage.view,
      firstMoment: firstMoment.view,
      secondMoment: secondMoment.view,
      lossHistory: lossHistory.view,
      status: {
        iterationCount: iterationCount.view,
        converged: converged.view,
        iterationLimitReached: iterationLimitReached.view,
        invalidCount: optimizerInvalidCount.view
      }
    }
  };
  fixture.graph.add(
    new GPUSplatTrainingStep({
      search: 'exhaustive',
      width,
      height,
      depths: depthsStorage.view,
      targetColors: targetColors.view,
      maximumTileSplats,
      maximumIterations,
      optimizerParameters: uploadFloats(optimizerParameters).view,
      output
    })
  );

  return {
    ...fixture,
    weightsStorage,
    depthsStorage,
    targetColors,
    renderedColors,
    loss,
    gradients,
    optimizerGradients,
    firstMoment,
    secondMoment,
    lossHistory,
    optimizerInvalidCount,
    readStatus: () =>
      Promise.all([
        complete.read(),
        invalidCount.read(),
        candidateOverflow.read(),
        approximation.read()
      ]),
    readOptimizerStatus: () =>
      Promise.all([
        iterationCount.read(),
        converged.read(),
        iterationLimitReached.read(),
        optimizerInvalidCount.read()
      ])
  };
}

function expectNear(actual: ArrayLike<number>, expected: ArrayLike<number>, tolerance: number) {
  expect(actual.length).toBe(expected.length);
  for (let index = 0; index < expected.length; index++) {
    expect(
      Number.isFinite(actual[index]) && Number.isFinite(expected[index]),
      `entry ${index}`
    ).toBe(true);
    expect(Math.abs(actual[index] - expected[index]), `entry ${index}`).toBeLessThanOrEqual(
      tolerance
    );
  }
}

it('matches central differences across four tiles and performs a bias-corrected Adam update', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const width = 9;
  const height = 9;
  const splats = [
    {
      color: [0.18, 0.25, 0.79],
      opacity: 0.62,
      mean: [4.1, 5.7],
      covariance: [10, -3, 12],
      depth: 2
    },
    // This foreground row is absent from the other tiles. Rank 1 must use their local slot 0.
    {
      color: [0.85, 0.2, 0.09],
      opacity: 0.67,
      mean: [3.25, 3.25],
      covariance: [0.375, 0, 0.5],
      depth: -1
    },
    {
      color: [0.38, 0.72, 0.22],
      opacity: 0.48,
      mean: [3.2, 3.7],
      covariance: [11, 3, 10],
      depth: 0.5
    }
  ] as const satisfies readonly TrainingReferenceSplat[];
  const weights = new Float32Array(
    splats.flatMap(splat => Array.from(getGPUSplatTrainingStepWeightValues(splat)))
  );
  const depths = Float32Array.from(splats, splat => splat.depth);
  const targetColors = Float32Array.from({length: width * height * 3}, (_, index) => {
    const pixel = Math.floor(index / 3);
    const column = pixel % width;
    const row = Math.floor(pixel / width);
    return (column + 2 * row + (index % 3)) % 5 < 2 ? 0 : 1;
  });
  const image = {width, height, targetColors};
  const reference = renderTrainingReference(image, splats);
  const physical = differencePhysicalSplats(image, splats);
  const optimizer = differenceOptimizerWeights(image, weights, depths);
  const fixture = makeTrainingFixture(device, width, height, targetColors, weights, depths);
  try {
    await fixture.run();
    expect(await fixture.readStatus()).toEqual([1, 0, 0, 1]);
    expect(await fixture.readOptimizerStatus()).toEqual([1, 0, 1, 0]);
    expectNear(await fixture.renderedColors.read(), reference.colors, 3e-6);
    expectNear(await fixture.loss.read(), [reference.loss], 2e-6);
    expectNear(await fixture.gradients.read(), physical, 2e-5);
    expectNear(await fixture.optimizerGradients.read(), optimizer, 2e-5);
    expectNear(
      await fixture.firstMoment.read(),
      optimizer.map(gradient => (1 - BETA1) * gradient),
      1e-5
    );
    expectNear(
      await fixture.secondMoment.read(),
      optimizer.map(gradient => (1 - BETA2) * gradient ** 2),
      2e-6
    );
    const updated = await fixture.weightsStorage.read();
    expectNear(
      updated,
      optimizer.map(
        (gradient, index) =>
          weights[index] - (LEARNING_RATE * gradient) / (Math.abs(gradient) + EPSILON)
      ),
      2e-5
    );
    expectNear(await fixture.lossHistory.read(), [reference.loss, -13], 2e-6);

    // Same graph, new state. Post-budget replay evaluates the final weights without updating.
    await fixture.run();
    const final = renderTrainingReference(image, decodeReferenceSplats(updated, depths));
    expectNear(await fixture.renderedColors.read(), final.colors, 3e-6);
    expectNear(await fixture.lossHistory.read(), [reference.loss, final.loss], 2e-6);
    expect(final.loss).toBeLessThan(reference.loss);
    expect(await fixture.weightsStorage.read()).toEqual(updated);
    expect(await fixture.readOptimizerStatus()).toEqual([1, 0, 1, 0]);
  } finally {
    fixture.destroy();
  }
});

it('keeps signed-zero ties stable and differentiates through a fully opaque front layer', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  // First layer's sigmoid rounds to 1 in float32. Reverse propagation still sees the blue suffix.
  const weights = new Float32Array([1, 0, 0, 32, 0.5, 0.5, 0, 0, 0, 0, 0, 1, 0, 0.5, 0.5, 0, 0, 0]);
  const depths = new Float32Array([0, -0]);
  const targetColors = new Float32Array([0.25, 0, 0.75]);
  const fixture = makeTrainingFixture(device, 1, 1, targetColors, weights, depths);
  try {
    await fixture.run();
    expect(await fixture.readStatus()).toEqual([1, 0, 0, 1]);
    expectNear(await fixture.renderedColors.read(), [1, 0, 0], 1e-7);
    expectNear(await fixture.loss.read(), [0.5], 1e-7);
    expectNear(
      await fixture.gradients.read(),
      [1 / 3, 0, -1 / 3, 0.5, 0, 0, 0, 0, 0, ...new Array<number>(9).fill(0)],
      1e-7
    );
    const optimizerGradients = await fixture.optimizerGradients.read();
    // d sigmoid(32) / d logit is positive even when its float32 value rounds to one.
    expect(optimizerGradients[3]).toBeGreaterThan(6.3e-15);
    expect(optimizerGradients[3]).toBeLessThan(6.4e-15);
  } finally {
    fixture.destroy();
  }
});

it('projects a boundary update and scores the constrained iterate on the next encoding', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const weights = new Float32Array([1, 0, 0, 0, 1.5, 0.5, 3, 0, 0]);
  const depths = new Float32Array([0]);
  const targetColors = new Float32Array([1, 0, 0]);
  const fixture = makeTrainingFixture(device, 1, 1, targetColors, weights, depths, {
    optimizerParameters: getGPUAdamStepParameterValues()
  });
  try {
    await fixture.run();
    expect(await fixture.readStatus()).toEqual([1, 0, 0, 1]);
    expect(await fixture.readOptimizerStatus()).toEqual([1, 0, 1, 0]);
    const updated = await fixture.weightsStorage.read();
    expect(updated[6]).toBe(3);
    expect(updated[0]).toBeGreaterThan(weights[0]);
    const first = await fixture.firstMoment.read();
    const second = await fixture.secondMoment.read();
    expect(first[6]).toBeLessThan(0);
    expect(second[6]).toBeGreaterThan(0);
    const initialLoss = (await fixture.loss.read())[0];
    await fixture.run();
    expect(await fixture.readStatus()).toEqual([1, 0, 0, 1]);
    expect(await fixture.readOptimizerStatus()).toEqual([1, 0, 1, 0]);
    expect(await fixture.weightsStorage.read()).toEqual(updated);
    expect(await fixture.firstMoment.read()).toEqual(first);
    expect(await fixture.secondMoment.read()).toEqual(second);
    const reference = renderTrainingReference(
      {width: 1, height: 1, targetColors},
      decodeReferenceSplats(updated, depths)
    );
    expectNear(await fixture.lossHistory.read(), [initialLoss, reference.loss], 2e-7);
  } finally {
    fixture.destroy();
  }
});

it.each([
  {colors: [1, 1 + 2 ** -23, -6], target: 0, rendered: 2 ** -25},
  {colors: [1, 1 + 2 ** -23], target: 0.75, rendered: 0.75}
])('keeps the L1 slope for a one-bit signed RGB residual ($target)', async ({
  colors,
  target,
  rendered
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const weights = new Float32Array(colors.flatMap(red => [red, 0, 0, 0, 0.5, 0.5, 0, 0, 0]));
  const depths = Float32Array.from(colors, (_, row) => row);
  const fixture = makeTrainingFixture(
    device,
    1,
    1,
    new Float32Array([target, 0, 0]),
    weights,
    depths
  );
  try {
    await fixture.run();
    expectNear(await fixture.renderedColors.read(), [rendered, 0, 0], 1e-12);
    expectNear(await fixture.loss.read(), [2 ** -25 / 3], 1e-12);
    const physical = await fixture.gradients.read();
    const optimizer = await fixture.optimizerGradients.read();
    // Analytic derivatives on the positive residual branch, away from a finite-difference kink.
    const expectedRed = colors.map((_, row) => 2 ** -(row + 1) / 3);
    expectNear(
      physical.filter((_, component) => component % 9 === 0),
      expectedRed,
      2e-8
    );
    expectNear(
      optimizer.filter((_, component) => component % 9 === 0),
      expectedRed,
      2e-8
    );
  } finally {
    fixture.destroy();
  }
});

it.each([17, 32])('uses the representable transmission for a front logit of %i', async logit => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const opacity = logit === 17 ? 1 - 2 ** -24 : 1;
  const transmission = 1 - opacity;
  const weights = new Float32Array([
    0,
    0,
    0,
    logit,
    0.5,
    0.5,
    0,
    0,
    0,
    1,
    0,
    0,
    0,
    0.5,
    0.5,
    0,
    0,
    0
  ]);
  const fixture = makeTrainingFixture(
    device,
    1,
    1,
    new Float32Array(3),
    weights,
    new Float32Array([0, 1])
  );
  try {
    await fixture.run();
    expectNear(await fixture.renderedColors.read(), [transmission / 2, 0, 0], 1e-12);
    expectNear(await fixture.loss.read(), [transmission / 6], 1e-12);
    const gradients = await fixture.gradients.read();
    expectNear([gradients[0]], [transmission > 0 ? opacity / 3 : 0], 2e-8);
    expectNear([gradients[9]], [transmission / 6], 1e-12);
  } finally {
    fixture.destroy();
  }
});

it('includes the exact four-sigma pixel and accepts shared depth and loss storage', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const width = 17;
  const height = 2;
  // Unit Cholesky diagonal and half-integer center give an exact four-pixel displacement.
  const weights = new Float32Array([1, 0, 0, 0, 5.5, 0.5, 0, 0, 0]);
  const depths = new Float32Array([0]);
  const targetColors = new Float32Array(width * height * 3);
  const fixture = makeTrainingFixture(device, width, height, targetColors, weights, depths, {
    packDepthAndLoss: true
  });
  try {
    await fixture.run();
    expect(await fixture.readStatus()).toEqual([1, 0, 0, 1]);
    expect(await fixture.readOptimizerStatus()).toEqual([1, 0, 1, 0]);
    const rendered = await fixture.renderedColors.read();
    expectNear(rendered.slice(3 * 8, 3 * 9), [0.5 * Math.exp(-4.5), 0, 0], 2e-7);
    expectNear(rendered.slice(3 * 9, 3 * 10), [0.5 * Math.exp(-8), 0, 0], 1e-9);
    expectNear(rendered.slice(3 * 10, 3 * 11), [0, 0, 0], 0);
    expectNear(rendered.slice(3 * 16, 3 * 17), [0, 0, 0], 0);
    const reference = renderTrainingReference(
      {width, height, targetColors},
      decodeReferenceSplats(weights, depths)
    );
    expectNear(await fixture.loss.read(), [reference.loss], 2e-7);
    const sharedWords = await readFloats(fixture.depthsStorage.buffer);
    expectNear(sharedWords.slice(0, 1), depths, 0);
  } finally {
    fixture.destroy();
  }
});

const replayFailures = ['invalid data', 'candidate overflow'] as const;
it.each(
  replayFailures
)('preserves Adam state through %s and clears raster status on recovery', async failure => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const width = 8;
  const height = 2;
  const weights = new Float32Array([1, 0, 0, 0, 5.5, 0.5, 0, 0, 0, 0, 0, 1, 0, 40.5, 0.5, 0, 0, 0]);
  const depths = new Float32Array([0, 1]);
  const targetColors = new Float32Array(width * height * 3);
  const fixture = makeTrainingFixture(device, width, height, targetColors, weights, depths, {
    maximumTileSplats: 1,
    maximumIterations: 3
  });
  try {
    await fixture.run();
    expect(await fixture.readStatus()).toEqual([1, 0, 0, 1]);
    expect(await fixture.readOptimizerStatus()).toEqual([1, 0, 0, 0]);
    const updated = await fixture.weightsStorage.read();
    const first = await fixture.firstMoment.read();
    const second = await fixture.secondMoment.read();
    const history = await fixture.lossHistory.read();
    expect(first[0]).toBeGreaterThan(0);
    expect(second[0]).toBeGreaterThan(0);

    const weightsAtRejection = Float32Array.from(updated);
    if (failure === 'candidate overflow') {
      weightsAtRejection[13] = weightsAtRejection[4];
      fixture.weightsStorage.buffer.write(weightsAtRejection, BYTE_OFFSET);
    } else {
      fixture.depthsStorage.buffer.write(new Float32Array([0, NaN]), BYTE_OFFSET);
      fixture.targetColors.buffer.write(new Float32Array([-0.1]), BYTE_OFFSET);
    }
    await fixture.run();
    expect(await fixture.readStatus()).toEqual(
      failure === 'candidate overflow' ? [0, 0, 1, 1] : [0, 2, 0, 1]
    );
    expect(await fixture.readOptimizerStatus()).toEqual([1, 0, 0, 1]);
    expect((await fixture.loss.read())[0]).toBeNaN();
    expect((await fixture.gradients.read()).every(Number.isNaN)).toBe(true);
    expect((await fixture.optimizerGradients.read()).every(Number.isNaN)).toBe(true);
    expectNear(await fixture.weightsStorage.read(), weightsAtRejection, 0);
    expect(await fixture.firstMoment.read()).toEqual(first);
    expect(await fixture.secondMoment.read()).toEqual(second);
    expect(await fixture.lossHistory.read()).toEqual(history);

    fixture.weightsStorage.buffer.write(Float32Array.from(updated), BYTE_OFFSET);
    fixture.depthsStorage.buffer.write(depths, BYTE_OFFSET);
    fixture.targetColors.buffer.write(targetColors, BYTE_OFFSET);
    await fixture.run();
    expect(await fixture.readStatus()).toEqual([1, 0, 0, 1]);
    expect(await fixture.readOptimizerStatus()).toEqual([1, 0, 0, 1]);
    expect(await fixture.weightsStorage.read()).toEqual(updated);
    expect(await fixture.firstMoment.read()).toEqual(first);
    expect(await fixture.secondMoment.read()).toEqual(second);

    // Clear the invalid latch to resume from the step's retained optimizer state.
    fixture.optimizerInvalidCount.buffer.write(new Uint32Array(1), BYTE_OFFSET);
    await fixture.run();
    expect(await fixture.readOptimizerStatus()).toEqual([2, 0, 0, 0]);
    expect((await fixture.weightsStorage.read())[0]).toBeLessThan(updated[0]);
  } finally {
    fixture.destroy();
  }
});
