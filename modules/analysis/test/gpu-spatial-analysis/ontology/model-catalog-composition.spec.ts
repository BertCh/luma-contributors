// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {
  getGPUDenseNetworkControlValues,
  getGPUDenseNetworkLayout,
  GPUDenseNetwork
} from '../../../src/analysis-core/dense-network/index';
import {getGPUAnalysisOperator} from '../../../src/gpu-spatial-analysis/ontology/all-entry-points/analysis-operator-catalog';
import {getGPUAnalysisModelCapability} from '../../../src/gpu-spatial-analysis/ontology/model-catalog/index';
import {
  GPUModelTensorInput,
  GPUModelTensorOutput
} from '../../../src/raster-analysis/model-tensor/index';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../../spatial-test-utils';
import {
  COMPOSITION_GRID,
  COMPOSITION_LAYERS,
  COMPOSITION_NEAR_INFRARED,
  COMPOSITION_RED,
  COMPOSITION_WEIGHTS,
  checkCompositionPorts,
  evaluateCompositionOnCPU,
  makeCompositionModel
} from './model-catalog-composition-reference';

it('composes catalog-resolved raster preparation, a dense network and raster restoration', async () => {
  const entryPoint = '@luma-contributors/analysis/raster-analysis';
  const inputOperator = getGPUAnalysisOperator({
    package: entryPoint,
    exportName: 'GPUModelTensorInput'
  });
  const outputOperator = getGPUAnalysisOperator({
    package: entryPoint,
    exportName: 'GPUModelTensorOutput'
  });
  const networkOperator = getGPUAnalysisOperator({
    package: '@luma-contributors/analysis/analysis-core',
    exportName: 'GPUDenseNetwork'
  });
  expect(inputOperator?.exportName).toBe(GPUModelTensorInput.name);
  expect(outputOperator?.exportName).toBe(GPUModelTensorOutput.name);
  expect(networkOperator?.exportName).toBe(GPUDenseNetwork.name);
  const capability = networkOperator && getGPUAnalysisModelCapability(networkOperator);
  if (!capability) throw new Error('GPUDenseNetwork capability is missing');
  expect(capability.weights.binding).toBe('packed-float32');
  const model = makeCompositionModel(capability);

  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const {graph, view} = fixture;
  const pixelCount = COMPOSITION_GRID.width * COMPOSITION_GRID.height;
  try {
    const red = view('float32', Float32Array.from(COMPOSITION_RED));
    const nearInfrared = view('float32', Float32Array.from(COMPOSITION_NEAR_INFRARED));
    const inputTensor = view('float32', new Float32Array(pixelCount * 2));
    const inputValidity = view('uint32', new Uint32Array(pixelCount));
    const inputComplete = view('uint32', new Uint32Array(1));
    const predictions = view('float32', new Float32Array(pixelCount * 2));
    const predictionComplete = view('uint32', new Uint32Array(1));
    checkCompositionPorts(capability, model, {
      inputs: inputTensor.view,
      predictions: predictions.view,
      complete: predictionComplete.view
    });
    const preparer = new GPUModelTensorInput({
      device,
      model,
      sourceGrid: COMPOSITION_GRID,
      bands: [
        {
          id: 'red',
          format: 'float32',
          storage: {kind: 'buffer', values: red.view},
          scale: 2,
          offset: 1
        },
        {
          id: 'nearInfrared',
          format: 'float32',
          storage: {kind: 'buffer', values: nearInfrared.view}
        }
      ],
      output: {
        tensor: inputTensor.view,
        validity: inputValidity.view,
        status: {complete: inputComplete.view}
      }
    });
    graph.add(preparer);

    const modelWeights = view('float32', Float32Array.from(COMPOSITION_WEIGHTS));
    const layout = getGPUDenseNetworkLayout(2, COMPOSITION_LAYERS);
    const controls = view('float32', getGPUDenseNetworkControlValues(layout));
    graph.add(
      new GPUDenseNetwork({
        rowCount: pixelCount,
        inputWidth: model.input.bands.length,
        layers: COMPOSITION_LAYERS,
        inputs: inputTensor.view,
        parameters: modelWeights.view,
        controls: controls.view,
        output: {predictions: predictions.view, status: {complete: predictionComplete.view}}
      })
    );

    const restored = view('float32', new Float32Array(pixelCount * 2));
    const restoredValidity = view('uint32', new Uint32Array(pixelCount));
    const restoredComplete = view('uint32', new Uint32Array(1));
    const restorer = new GPUModelTensorOutput({
      device,
      model,
      geometry: preparer.geometry,
      predictions: predictions.view,
      inputValidity: inputValidity.view,
      predictionStatus: {complete: predictionComplete.view},
      output: {
        values: restored.view,
        validity: restoredValidity.view,
        status: {complete: restoredComplete.view}
      }
    });
    graph.add(restorer);
    expect(restorer.geometry.sourceGrid.affine).toEqual(COMPOSITION_GRID.affine);
    expect(restorer.bands.map(band => band.id)).toEqual(['first', 'second']);

    await fixture.run();
    const expected = evaluateCompositionOnCPU(COMPOSITION_RED, COMPOSITION_NEAR_INFRARED);
    expect(await readFloats(restored.buffer)).toEqual(expected);
    expect(await readIntegers(restoredValidity.buffer)).toEqual([1, 1, 1, 1, 1, 1]);
    for (const complete of [inputComplete, predictionComplete, restoredComplete]) {
      expect(await readIntegers(complete.buffer)).toEqual([1]);
    }

    modelWeights.buffer.write(Float32Array.of(NaN, ...COMPOSITION_WEIGHTS.slice(1)));
    await fixture.run();
    expect(await readIntegers(inputComplete.buffer)).toEqual([1]);
    expect(await readIntegers(predictionComplete.buffer)).toEqual([0]);
    expect(await readIntegers(restoredComplete.buffer)).toEqual([0]);
    expect(await readIntegers(restoredValidity.buffer)).toEqual([0, 0, 0, 0, 0, 0]);
    expect(await readFloats(restored.buffer)).toEqual(new Array<number>(pixelCount * 2).fill(NaN));
  } finally {
    fixture.destroy();
  }
});

it('suppresses finite predictions when the model certificate is cleared', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const capability = getGPUAnalysisModelCapability('GPUDenseNetwork');
  if (!capability) throw new Error('GPUDenseNetwork capability is missing');
  const model = makeCompositionModel(capability);
  const fixture = makeSpatialFixture(device);
  const {graph, view} = fixture;
  try {
    const finitePredictions = Float32Array.of(7, 2.5, 0, 9.5, 14, 9.5, 7, 16.5, 12, 19.5, 23, 20.5);
    const predictions = view('float32', finitePredictions);
    const inputValidity = view('uint32', Uint32Array.of(1, 1, 1, 1, 1, 1));
    const predictionComplete = view('uint32', Uint32Array.of(1));
    const restored = view('float32', new Float32Array(12));
    const validity = view('uint32', new Uint32Array(6));
    const complete = view('uint32', new Uint32Array(1));
    graph.add(
      new GPUModelTensorOutput({
        device,
        model,
        geometry: {sourceGrid: COMPOSITION_GRID, modelSize: [3, 2]},
        predictions: predictions.view,
        inputValidity: inputValidity.view,
        predictionStatus: {complete: predictionComplete.view},
        output: {values: restored.view, validity: validity.view, status: {complete: complete.view}}
      })
    );
    await fixture.run();
    expect(await readFloats(restored.buffer)).toEqual(
      evaluateCompositionOnCPU(COMPOSITION_RED, COMPOSITION_NEAR_INFRARED)
    );
    expect(await readIntegers(validity.buffer)).toEqual([1, 1, 1, 1, 1, 1]);
    expect(await readIntegers(complete.buffer)).toEqual([1]);

    predictionComplete.buffer.write(Uint32Array.of(0));
    await fixture.run();
    expect(await readFloats(predictions.buffer)).toEqual(Array.from(finitePredictions));
    expect(await readIntegers(inputValidity.buffer)).toEqual([1, 1, 1, 1, 1, 1]);
    expect(await readFloats(restored.buffer)).toEqual(new Array<number>(12).fill(NaN));
    expect(await readIntegers(validity.buffer)).toEqual([0, 0, 0, 0, 0, 0]);
    expect(await readIntegers(complete.buffer)).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});
