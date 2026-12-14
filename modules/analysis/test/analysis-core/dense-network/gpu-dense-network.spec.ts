// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUGather} from '@luma.gl/graph/gpu-primitives';
import {expect, it} from 'vitest';
import {
  getGPUDenseNetworkControlValues,
  getGPUDenseNetworkLayout,
  GPUDenseNetwork,
  initializeGPUDenseNetworkParameters,
  type GPUDenseNetworkControlSettings,
  type GPUDenseNetworkLayer
} from '../../../src/analysis-core/dense-network';
import {getGPUAdamStepParameterValues} from '../../../src/analysis-core/kernels/adam-step-parameters';
import {GPUAdamStep} from '../../../src/analysis-core/kernels/gpu-adam-step';
import {
  getGPUFittingMinibatchOrderParameterValues,
  GPUFittingMinibatchOrder
} from '../../../src/analysis-core/kernels/gpu-fitting-minibatch-order';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../../spatial-test-utils';
import {
  createDenseNetworkTrainingCase,
  evaluateDenseNetworkReference,
  getReferenceAdamHistory
} from './dense-network-reference';

function expectArrayNear(
  actual: number[],
  expected: ArrayLike<number>,
  absolute: number,
  relative: number
) {
  expect(actual).toHaveLength(expected.length);
  let worst = 0;
  let worstIndex = 0;
  for (const [index, value] of actual.entries()) {
    const scaledError =
      Math.abs(value - expected[index]) / (absolute + relative * Math.abs(expected[index]));
    if (!(scaledError <= worst)) {
      worst = scaledError;
      worstIndex = index;
    }
    if (!Number.isFinite(scaledError)) break;
  }
  expect(
    worst,
    `index ${worstIndex}: got ${actual[worstIndex]}, expected ${expected[worstIndex]}`
  ).toBeLessThanOrEqual(1);
}

it('evaluates a normalized, mixed-activation Huber batch and repeats both gradients bitwise across an odd tree', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const rowCount = 517;
    const layers = [
      {width: 3, activation: 'gelu', layerNorm: true},
      {width: 4, activation: 'sine'},
      {width: 3, activation: 'relu'},
      {width: 2, activation: 'tanh'},
      {width: 2, activation: 'sigmoid'}
    ] as const satisfies readonly GPUDenseNetworkLayer[];
    const layout = getGPUDenseNetworkLayout(2, layers);
    const inputData = Float32Array.from(
      {length: 2 * rowCount},
      (_, index) => Math.cos(index * 0.39) + ((index % 7) - 3) * 0.08
    );
    const targetsData = Float32Array.from(
      {length: 2 * rowCount},
      (_, index) => 0.5 + 0.85 * Math.sin(index * 0.17)
    );
    const modelData = initializeGPUDenseNetworkParameters(layout, [81, 12], {scheme: 'glorot'});
    const normalized = layout.layers[0];
    modelData.set([0.7, -1.1, 1.3], normalized.scaleOffset);
    modelData.set([0.27, 0.36, -0.29], normalized.shiftOffset);
    const rectified = layout.layers[2];
    // Sine inputs lie in [-1, 1]; exercise both ReLU branches with margin from the kink.
    modelData.fill(0.1, rectified.weightOffset, rectified.biasOffset);
    modelData.set([0.55, -0.6, 0.65], rectified.biasOffset);
    const initialControls = getGPUDenseNetworkControlValues(layout, {
      sineFrequencies: [1, 1.7, 1, 1, 1],
      layerNormEpsilons: [0.11, 1e-5, 1e-5, 1e-5, 1e-5],
      huberDelta: 0.27
    });
    const inputs = fixture.view('float32', inputData, 12);
    const targets = fixture.view('float32', targetsData, 4);
    const parameters = fixture.view('float32', modelData, 252);
    const controls = fixture.view('float32', initialControls, 8);
    const predictions = fixture.view(
      'float32',
      new Float32Array(targetsData.length).fill(-999),
      68
    );
    const parameterGradients = fixture.view(
      'float32',
      new Float32Array(modelData.length).fill(-999),
      252
    );
    const inputGradients = fixture.view(
      'float32',
      new Float32Array(inputData.length).fill(-999),
      48
    );
    const meanLoss = fixture.view('float32', Float32Array.of(-999), 4);
    const complete = fixture.view('uint32', Uint32Array.of(123), 4);
    fixture.graph.add(
      new GPUDenseNetwork({
        rowCount,
        inputWidth: 2,
        layers,
        inputs: inputs.view,
        parameters: parameters.view,
        controls: controls.view,
        output: {predictions: predictions.view, status: {complete: complete.view}},
        backward: {
          targets: targets.view,
          loss: 'huber',
          meanLoss: meanLoss.view,
          parameterGradients: parameterGradients.view,
          inputGradients: inputGradients.view
        }
      })
    );
    const compare = async (controlData: Float32Array) => {
      const oracle = evaluateDenseNetworkReference(layout, controlData, inputData, modelData, {
        targets: targetsData,
        loss: 'huber'
      });
      expect(await readIntegers(complete.buffer, complete.view.byteOffset)).toEqual([1]);
      expectArrayNear(
        await readFloats(predictions.buffer, predictions.view.byteOffset),
        oracle.predictions,
        2e-5,
        2e-5
      );
      expectArrayNear(
        await readFloats(parameterGradients.buffer, parameterGradients.view.byteOffset),
        oracle.parameterGradients,
        2e-5,
        6e-5
      );
      expectArrayNear(
        await readFloats(inputGradients.buffer, inputGradients.view.byteOffset),
        oracle.inputGradients,
        2e-6,
        6e-5
      );
      expectArrayNear(
        await readFloats(meanLoss.buffer, meanLoss.view.byteOffset),
        [oracle.meanLoss],
        2e-6,
        2e-5
      );
    };
    await fixture.run();
    await compare(initialControls);
    const initialPredictions = await readFloats(predictions.buffer, predictions.view.byteOffset);
    const initialParameterBits = await readIntegers(parameterGradients.buffer);
    const initialInputBits = await readIntegers(inputGradients.buffer);
    await fixture.run();
    expect(await readIntegers(parameterGradients.buffer)).toEqual(initialParameterBits);
    expect(await readIntegers(inputGradients.buffer)).toEqual(initialInputBits);

    const updatedControls = getGPUDenseNetworkControlValues(layout, {
      sineFrequencies: [1, 0.9, 1, 1, 1],
      layerNormEpsilons: [0.3, 1e-5, 1e-5, 1e-5, 1e-5],
      huberDelta: 0.65
    });
    controls.buffer.write(updatedControls, controls.view.byteOffset);
    await fixture.run();
    await compare(updatedControls);
    const updatedPredictions = await readFloats(predictions.buffer, predictions.view.byteOffset);
    expect(
      Math.max(
        ...updatedPredictions.map((value, index) => Math.abs(value - initialPredictions[index]))
      )
    ).toBeGreaterThan(1e-3);

    // Invalid runtime controls and then invalid input data each clear the certificate.
    controls.buffer.write(Float32Array.of(0), controls.view.byteOffset + 2 * 4);
    await fixture.run();
    expect(await readIntegers(complete.buffer, complete.view.byteOffset)).toEqual([0]);
    expect((await readFloats(meanLoss.buffer, meanLoss.view.byteOffset))[0]).toBeNaN();
    controls.buffer.write(initialControls, controls.view.byteOffset);
    inputs.buffer.write(Float32Array.of(Number.NaN), inputs.view.byteOffset);
    await fixture.run();
    expect(await readIntegers(complete.buffer, complete.view.byteOffset)).toEqual([0]);
    expect((await readFloats(meanLoss.buffer, meanLoss.view.byteOffset))[0]).toBeNaN();
    inputs.buffer.write(inputData, inputs.view.byteOffset);
    await fixture.run();
    await compare(initialControls);
    expect(await readIntegers(parameterGradients.buffer)).toEqual(initialParameterBits);
    expect(await readIntegers(inputGradients.buffer)).toEqual(initialInputBits);
    // Logical views start well inside the caller's buffers; leading padding is untouched.
    expect(
      initialParameterBits
        .slice(0, parameterGradients.view.byteOffset / 4)
        .every(word => word === 0)
    ).toBe(true);
  } finally {
    fixture.destroy();
  }
}, 60_000);

it('routes a caller-provided output adjoint and supports forward-only evaluation', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const layers = [{width: 2}];
    const layout = getGPUDenseNetworkLayout(2, layers);
    const inputData = Float32Array.of(2, -1);
    const modelData = Float32Array.of(1, 2, 3, 4, 0.5, -0.5);
    const adjoint = Float32Array.of(3, 5);
    const controlData = getGPUDenseNetworkControlValues(layout);
    const inputs = fixture.view('float32', inputData);
    const parameters = fixture.view('float32', modelData);
    const controls = fixture.view('float32', controlData);
    const signal = fixture.view('float32', adjoint);
    const predictions = fixture.view('float32', new Float32Array(2));
    const inference = fixture.view('float32', new Float32Array(2));
    const parameterGradients = fixture.view('float32', new Float32Array(6));
    const inputGradients = fixture.view('float32', new Float32Array(2));
    const complete = fixture.view('uint32', Uint32Array.of(0));
    const inferenceComplete = fixture.view('uint32', Uint32Array.of(0));
    const common = {
      rowCount: 1,
      inputWidth: 2,
      layers,
      inputs: inputs.view,
      parameters: parameters.view,
      controls: controls.view
    };
    fixture.graph.add(
      new GPUDenseNetwork({
        ...common,
        id: 'external-adjoint',
        output: {predictions: predictions.view, status: {complete: complete.view}},
        backward: {
          outputGradients: signal.view,
          parameterGradients: parameterGradients.view,
          inputGradients: inputGradients.view
        }
      })
    );
    fixture.graph.add(
      new GPUDenseNetwork({
        ...common,
        id: 'forward-only',
        output: {predictions: inference.view, status: {complete: inferenceComplete.view}}
      })
    );
    await fixture.run();
    const expected = evaluateDenseNetworkReference(layout, controlData, inputData, modelData, {
      outputGradients: adjoint
    });
    expect(await readFloats(predictions.buffer)).toEqual([...expected.predictions]);
    expect(await readFloats(inference.buffer)).toEqual([-0.5, -0.5]);
    expect(await readFloats(parameterGradients.buffer)).toEqual([...expected.parameterGradients]);
    expect(await readFloats(inputGradients.buffer)).toEqual([...expected.inputGradients]);
    expect(await readIntegers(complete.buffer)).toEqual([1]);
    expect(await readIntegers(inferenceComplete.buffer)).toEqual([1]);
  } finally {
    fixture.destroy();
  }
});

it('fits a 2-16-16-1 network through Philox batching and 48 Adam steps, matching the float64 history', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const {
      rowCount,
      layers,
      layout,
      controls: controlData,
      inputs: inputsData,
      initial,
      targets: targetsData,
      settings
    } = createDenseNetworkTrainingCase();
    const inputs = fixture.view('float32', inputsData);
    const targets = fixture.view('float32', targetsData);
    const order = fixture.view('uint32', new Uint32Array(rowCount));
    const orderParameters = fixture.view(
      'uint32',
      getGPUFittingMinibatchOrderParameterValues([719, 12], 3)
    );
    const batchInputs = fixture.view('float32', new Float32Array(inputsData.length));
    const batchTargets = fixture.view('float32', new Float32Array(targetsData.length));
    fixture.graph.add(
      new GPUFittingMinibatchOrder({
        rowCount,
        parameters: orderParameters.view,
        output: {order: order.view}
      })
    );
    const pairedRows = (view: typeof inputs.view) =>
      fixture.graph.createDataView(view.buffer, {format: 'float32x2', length: rowCount});
    fixture.graph.add(
      new GPUGather({
        id: 'batch-inputs',
        source: pairedRows(inputs.view),
        indices: order.view,
        output: pairedRows(batchInputs.view)
      })
    );
    fixture.graph.add(
      new GPUGather({
        id: 'batch-targets',
        source: targets.view,
        indices: order.view,
        output: batchTargets.view
      })
    );
    const controls = fixture.view('float32', controlData);
    const weights = fixture.view('float32', initial);
    const predictions = fixture.view('float32', new Float32Array(rowCount));
    const gradients = fixture.view('float32', new Float32Array(layout.parameterCount));
    const inputGradients = fixture.view('float32', new Float32Array(inputsData.length));
    const loss = fixture.view('float32', Float32Array.of(-999));
    const complete = fixture.view('uint32', Uint32Array.of(0));
    fixture.graph.add(
      new GPUDenseNetwork({
        rowCount,
        inputWidth: 2,
        layers,
        inputs: batchInputs.view,
        parameters: weights.view,
        controls: controls.view,
        output: {predictions: predictions.view, status: {complete: complete.view}},
        backward: {
          targets: batchTargets.view,
          loss: 'mse',
          meanLoss: loss.view,
          parameterGradients: gradients.view,
          inputGradients: inputGradients.view
        }
      })
    );
    const adamParameters = fixture.view('float32', getGPUAdamStepParameterValues(settings));
    const firstMoment = fixture.view('float32', new Float32Array(layout.parameterCount));
    const secondMoment = fixture.view('float32', new Float32Array(layout.parameterCount));
    const lossHistory = fixture.view('float32', new Float32Array(settings.steps + 1).fill(-999));
    const iterationCount = fixture.view('uint32', Uint32Array.of(0));
    const converged = fixture.view('uint32', Uint32Array.of(0));
    const iterationLimitReached = fixture.view('uint32', Uint32Array.of(0));
    const invalidCount = fixture.view('uint32', Uint32Array.of(0));
    fixture.graph.add(
      new GPUAdamStep({
        gradients: gradients.view,
        loss: loss.view,
        parameters: adamParameters.view,
        maximumIterations: settings.steps,
        output: {
          weights: weights.view,
          firstMoment: firstMoment.view,
          secondMoment: secondMoment.view,
          lossHistory: lossHistory.view,
          status: {
            iterationCount: iterationCount.view,
            converged: converged.view,
            iterationLimitReached: iterationLimitReached.view,
            invalidCount: invalidCount.view
          }
        }
      })
    );
    // The last submission evaluates the final weights; it records loss without updating them.
    await fixture.run(settings.steps + 1);
    const history = await readFloats(lossHistory.buffer);
    const expected = getReferenceAdamHistory(
      layout,
      controlData,
      inputsData,
      initial,
      targetsData,
      settings
    );
    expectArrayNear(history, expected, 6e-5, 5e-4);
    expect(history[settings.steps]).toBeLessThan(history[0] * 0.2);
    expect(await readIntegers(complete.buffer)).toEqual([1]);
    expect(await readIntegers(iterationCount.buffer)).toEqual([settings.steps]);
    expect(await readIntegers(converged.buffer)).toEqual([0]);
    expect(await readIntegers(iterationLimitReached.buffer)).toEqual([1]);
    expect(await readIntegers(invalidCount.buffer)).toEqual([0]);
    const permutation = await readIntegers(order.buffer);
    expect(permutation).not.toEqual(Array.from({length: rowCount}, (_, index) => index));
    expect([...permutation].sort((first, second) => first - second)).toEqual(
      Array.from({length: rowCount}, (_, index) => index)
    );
    expect(await readFloats(batchInputs.buffer)).toEqual(
      permutation.flatMap(row => [inputsData[2 * row], inputsData[2 * row + 1]])
    );
    expect(await readFloats(batchTargets.buffer)).toEqual(permutation.map(row => targetsData[row]));
    // Reading the gathered buffers checks the gathers themselves. Prediction order also
    // proves that the network consumed the gathered rows on the final no-update submission.
    const finalModel = await readFloats(weights.buffer);
    const sourcePredictions = evaluateDenseNetworkReference(
      layout,
      controlData,
      inputsData,
      finalModel
    ).predictions;
    expectArrayNear(
      await readFloats(predictions.buffer),
      permutation.map(row => sourcePredictions[row]),
      2e-5,
      2e-5
    );
  } finally {
    fixture.destroy();
  }
}, 60_000);

type ScalarInputLayerCase = {
  id?: string;
  layer: GPUDenseNetworkLayer;
  inputs: number[];
  parameters: number[];
  settings?: GPUDenseNetworkControlSettings;
  backward?: {adjoint: number[]} | {targets: number[]; loss?: 'mse' | 'huber'};
};

function addScalarInputLayer(
  fixture: ReturnType<typeof makeSpatialFixture>,
  {id, layer, inputs, parameters, settings, backward}: ScalarInputLayerCase
) {
  const layout = getGPUDenseNetworkLayout(1, [layer]);
  const input = fixture.view('float32', Float32Array.from(inputs));
  const model = fixture.view('float32', Float32Array.from(parameters));
  const controls = fixture.view('float32', getGPUDenseNetworkControlValues(layout, settings));
  const predictions = fixture.view('float32', new Float32Array(inputs.length * layer.width));
  const complete = fixture.view('uint32', Uint32Array.of(0));
  const parameterGradients = fixture.view('float32', new Float32Array(layout.parameterCount));
  const inputGradients = fixture.view('float32', new Float32Array(inputs.length));
  const meanLoss = fixture.view('float32', new Float32Array(1));
  const outputGradients = {
    parameterGradients: parameterGradients.view,
    inputGradients: inputGradients.view
  };
  fixture.graph.add(
    new GPUDenseNetwork({
      id,
      rowCount: inputs.length,
      inputWidth: 1,
      layers: [layer],
      inputs: input.view,
      parameters: model.view,
      controls: controls.view,
      output: {predictions: predictions.view, status: {complete: complete.view}},
      backward: !backward
        ? undefined
        : 'targets' in backward
          ? {
              ...outputGradients,
              loss: backward.loss ?? 'huber',
              meanLoss: meanLoss.view,
              targets: fixture.view('float32', Float32Array.from(backward.targets)).view
            }
          : {
              ...outputGradients,
              outputGradients: fixture.view('float32', Float32Array.from(backward.adjoint)).view
            }
    })
  );
  return {
    layout,
    input,
    controls,
    predictions,
    complete,
    parameterGradients,
    inputGradients,
    meanLoss
  };
}

it('keeps LayerNorm predictions invariant to a representable large common shift', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const shifted = addScalarInputLayer(fixture, {
      layer: {width: 2, layerNorm: true},
      inputs: [0, 2 ** 24],
      parameters: [1, 1, 0, 2, 1, 1, 0, 0]
    });
    await fixture.run();
    const output = await readFloats(shifted.predictions.buffer);
    const magnitude = 1 / Math.sqrt(1 + Math.fround(1e-5));
    expectArrayNear(output, [-magnitude, magnitude, -magnitude, magnitude], 1e-6, 0);
    expect(output.slice(2)).toEqual(output.slice(0, 2));
    expect(await readIntegers(shifted.complete.buffer)).toEqual([1]);
  } finally {
    fixture.destroy();
  }
});

it('retains the epsilon-dependent LayerNorm bias gradients with an amplified adjoint', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const epsilon = Math.fround(1e-8);
    const differentiated = addScalarInputLayer(fixture, {
      layer: {width: 2, layerNorm: true},
      inputs: [0],
      parameters: [0, 0, 1, -1, 1, 1, 0, 0],
      settings: {layerNormEpsilons: [epsilon]},
      backward: {adjoint: [1e8, -1e8]}
    });
    await fixture.run();
    const biasOffset = differentiated.layout.layers[0].biasOffset;
    const expectedBiasGradient = (1e8 * epsilon) / (1 + epsilon) ** 1.5;
    const gradients = await readFloats(differentiated.parameterGradients.buffer);
    expectArrayNear(
      gradients.slice(biasOffset, biasOffset + 2),
      [expectedBiasGradient, -expectedBiasGradient],
      2e-6,
      1e-6
    );
    expect(await readIntegers(differentiated.complete.buffer)).toEqual([1]);
  } finally {
    fixture.destroy();
  }
});

it('gives exactly zero LayerNorm bias gradients for a constant upstream adjoint', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const network = addScalarInputLayer(fixture, {
      layer: {width: 3, layerNorm: true},
      inputs: [1],
      parameters: [0, 0, 0, 2, 2, 2, 1, 1, 1, 0, 0, 0],
      backward: {adjoint: [12600001, 12600001, 12600001]}
    });
    await fixture.run();
    const {biasOffset, width} = network.layout.layers[0];
    const gradients = await readFloats(network.parameterGradients.buffer);
    expect(gradients.slice(biasOffset, biasOffset + width).every(gradient => gradient === 0)).toBe(
      true
    );
    expect(await readIntegers(network.complete.buffer)).toEqual([1]);
  } finally {
    fixture.destroy();
  }
});

it('normalizes channels with an overflowing variance and preserves a tiny attenuated adjoint', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const forward = addScalarInputLayer(fixture, {
      id: 'large-layer-norm-spread',
      layer: {width: 2, layerNorm: true},
      inputs: [0],
      parameters: [0, 0, 2 ** 70, -(2 ** 70), 1, 1, 0, 0]
    });
    const epsilon = Math.fround(1e-30);
    const adjoint = 2 ** 100;
    const magnitude = 2 ** 30;
    const backward = addScalarInputLayer(fixture, {
      id: 'small-layer-norm-attenuation',
      layer: {width: 2, layerNorm: true},
      inputs: [0],
      parameters: [0, 0, magnitude, -magnitude, 1, 1, 0, 0],
      settings: {layerNormEpsilons: [epsilon]},
      backward: {adjoint: [adjoint, -adjoint]}
    });
    await fixture.run();
    expectArrayNear(await readFloats(forward.predictions.buffer), [1, -1], 0, 1e-6);
    const expected = (adjoint * epsilon) / (magnitude ** 2 + epsilon) ** 1.5;
    const gradients = await readFloats(backward.parameterGradients.buffer);
    const {biasOffset} = backward.layout.layers[0];
    expectArrayNear(gradients.slice(biasOffset, biasOffset + 2), [expected, -expected], 0, 2e-6);
    expect(await readIntegers(forward.complete.buffer)).toEqual([1]);
    expect(await readIntegers(backward.complete.buffer)).toEqual([1]);
  } finally {
    fixture.destroy();
  }
});

it('preserves a representable sigmoid gradient after the forward result saturates', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const network = addScalarInputLayer(fixture, {
      layer: {width: 1, activation: 'sigmoid'},
      inputs: [0],
      parameters: [0, 110],
      backward: {adjoint: [1e30]}
    });
    await fixture.run();
    expect(await readFloats(network.predictions.buffer)).toEqual([1]);
    const tail = Math.exp(-110);
    const expected = (Math.fround(1e30) * tail) / (1 + tail) ** 2;
    const gradients = await readFloats(network.parameterGradients.buffer);
    expectArrayNear(gradients.slice(1), [expected], 0, 2e-5);
    expect(await readIntegers(network.complete.buffer)).toEqual([1]);
  } finally {
    fixture.destroy();
  }
});

it('keeps the low-order weight and bias gradients within tiles and across merges', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const wide = 2 ** 24;
    const tileRows = 256;
    const makeNetwork = (id: string, adjoint: number[]) =>
      addScalarInputLayer(fixture, {
        id,
        layer: {width: 1},
        inputs: new Array<number>(adjoint.length).fill(1),
        parameters: [0, 0],
        backward: {adjoint}
      });
    const single = makeNetwork('one-gradient-tile', [wide, 1, -wide]);
    const pairedAdjoints = new Array<number>(2 * tileRows + 1).fill(0);
    pairedAdjoints[0] = wide;
    pairedAdjoints[1] = 1;
    pairedAdjoints[2 * tileRows] = -wide;
    const paired = makeNetwork('carry-tile-correction', pairedAdjoints);
    const mergedAdjoints = pairedAdjoints.slice();
    mergedAdjoints[1] = 0;
    mergedAdjoints[tileRows] = 1;
    const merged = makeNetwork('carry-merge-correction', mergedAdjoints);
    await fixture.run();
    for (const network of [single, paired, merged]) {
      expect(await readFloats(network.parameterGradients.buffer)).toEqual([1, 1]);
      expect(await readIntegers(network.complete.buffer)).toEqual([1]);
    }
  } finally {
    fixture.destroy();
  }
});

it('preserves MSE near the normal floor and handles a residual whose square overflows', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const small = addScalarInputLayer(fixture, {
      id: 'mse-small-residuals',
      layer: {width: 1},
      inputs: new Array<number>(512).fill(0),
      parameters: [0, 2 ** -63],
      backward: {targets: new Array<number>(512).fill(0), loss: 'mse'}
    });
    const inputs = new Array<number>(513).fill(0);
    inputs[0] = 2 ** 64;
    inputs[512] = 2 ** 65;
    const large = addScalarInputLayer(fixture, {
      id: 'mse-large-residuals',
      layer: {width: 1},
      inputs,
      parameters: [1, 0],
      backward: {targets: new Array<number>(inputs.length).fill(0), loss: 'mse'}
    });
    await fixture.run();
    expect(await readFloats(small.meanLoss.buffer)).toEqual([2 ** -126]);
    expectArrayNear(
      await readFloats(large.meanLoss.buffer),
      [(inputs[0] ** 2 + inputs[512] ** 2) / inputs.length],
      0,
      2e-6
    );
    expect(await readIntegers(small.complete.buffer)).toEqual([1]);
    expect(await readIntegers(large.complete.buffer)).toEqual([1]);
  } finally {
    fixture.destroy();
  }
});

it('preserves finite tanh and GELU gradients in their tails', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const tanh = addScalarInputLayer(fixture, {
      id: 'tanh-tail',
      layer: {width: 1, activation: 'tanh'},
      inputs: [0],
      parameters: [0, 10],
      backward: {adjoint: [1e8]}
    });
    const gelu = addScalarInputLayer(fixture, {
      id: 'gelu-tail',
      layer: {width: 1, activation: 'gelu'},
      inputs: [0],
      parameters: [0, -8],
      backward: {adjoint: [1e20]}
    });
    await fixture.run();
    // These values were computed independently in 70-digit arithmetic before float32 rounding.
    expectArrayNear(
      await readFloats(tanh.parameterGradients.buffer),
      [0, 0.8244614455767397],
      1e-7,
      2e-6
    );
    expectArrayNear(
      await readFloats(gelu.predictions.buffer),
      [-3.107782937501111e-21],
      1e-27,
      3e-5
    );
    expectArrayNear(
      await readFloats(gelu.parameterGradients.buffer),
      [0, -4.714784504106842],
      1e-7,
      3e-5
    );
    expect(await readIntegers(tanh.complete.buffer)).toEqual([1]);
    expect(await readIntegers(gelu.complete.buffer)).toEqual([1]);
  } finally {
    fixture.destroy();
  }
});

it('publishes a finite Huber loss and gradient when the unscaled residual would overflow', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const network = addScalarInputLayer(fixture, {
      layer: {width: 1},
      inputs: [0],
      parameters: [0, 2 ** 127],
      settings: {huberDelta: 1 / 16},
      backward: {targets: [-(2 ** 127)]}
    });
    await fixture.run();
    expect({
      prediction: await readFloats(network.predictions.buffer),
      loss: await readFloats(network.meanLoss.buffer),
      parameterGradients: await readFloats(network.parameterGradients.buffer),
      inputGradients: await readFloats(network.inputGradients.buffer),
      complete: await readIntegers(network.complete.buffer)
    }).toEqual({
      prediction: [2 ** 127],
      loss: [2 ** 124],
      parameterGradients: [0, 1 / 16],
      inputGradients: [0],
      complete: [1]
    });
  } finally {
    fixture.destroy();
  }
});

it('reduces signed SIREN phases at the supported boundary and clears status just outside it', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const network = addScalarInputLayer(fixture, {
      layer: {width: 1, activation: 'sine'},
      inputs: [2, -2],
      parameters: [1, 0],
      settings: {sineFrequencies: [64]},
      backward: {adjoint: [1, 2]}
    });
    await fixture.run();
    expectArrayNear(
      await readFloats(network.predictions.buffer),
      [Math.sin(128), -Math.sin(128)],
      3e-6,
      0
    );
    const slope = 64 * Math.cos(128);
    expectArrayNear(
      await readFloats(network.inputGradients.buffer),
      [slope, 2 * slope],
      2e-4,
      1e-6
    );
    expect(await readIntegers(network.complete.buffer)).toEqual([1]);

    network.input.buffer.write(Float32Array.of(2 + 2 ** -22, -2));
    await fixture.run();
    expect(await readIntegers(network.complete.buffer)).toEqual([0]);
    const predictions = await readFloats(network.predictions.buffer);
    expect(predictions[0]).toBeNaN();
    expectArrayNear(predictions.slice(1), [-Math.sin(128)], 3e-6, 0);

    network.input.buffer.write(Float32Array.of(32 + 2 ** -18, 0));
    network.controls.buffer.write(
      getGPUDenseNetworkControlValues(network.layout, {sineFrequencies: [786432]})
    );
    await fixture.run();
    expect(await readIntegers(network.complete.buffer)).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});
