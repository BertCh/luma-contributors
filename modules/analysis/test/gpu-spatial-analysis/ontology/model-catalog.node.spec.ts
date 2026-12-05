// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {
  getGPUDenseNetworkControlValues,
  getGPUDenseNetworkLayout,
  GPUDenseNetwork,
  type GPUDenseNetworkProps
} from '../../../src/analysis-core/dense-network/index';
import {getGPUAnalysisOperator} from '../../../src/gpu-spatial-analysis/ontology/all-entry-points/analysis-operator-catalog';
import {
  getGPUAnalysisModelCapability,
  getGPUAnalysisModelCapabilityCatalog
} from '../../../src/gpu-spatial-analysis/ontology/model-catalog/index';
import {planFourierNeuralOperator} from '../../../src/raster-analysis/fourier-neural-operator/fourier-neural-operator-parameters';
import {resolveGalileoShape} from '../../../src/raster-analysis/galileo-encoder/gpu-raster-galileo-encoder';
import {
  GPUModelTensorInput,
  validateGPUModelCapability
} from '../../../src/raster-analysis/model-tensor/index';
import {resolveRasterOpticalFlowShape} from '../../../src/raster-analysis/optical-flow/gpu-raster-optical-flow';
import {createKernelAuditContext} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {
  COMPOSITION_GRID,
  COMPOSITION_LAYERS,
  COMPOSITION_NEAR_INFRARED,
  COMPOSITION_RED,
  checkCompositionPorts,
  evaluateCompositionOnCPU,
  makeCompositionModel
} from './model-catalog-composition-reference';

function requireModel(exportName: string) {
  const model = getGPUAnalysisModelCapability(exportName);
  if (!model) throw new Error(`Missing model catalog record for ${exportName}`);
  return model;
}

it('joins immutable model records to existing operators by exact catalog identity', () => {
  const rasterPackage = '@luma-contributors/analysis/raster-analysis';
  const corePackage = '@luma-contributors/analysis/analysis-core';
  const expected = [
    `${corePackage}:GPUDenseNetwork`,
    `${rasterPackage}:GPUDFineObjectDetectionHead`,
    ...[
      'GPUFlorence2',
      'GPUFourierNeuralOperator',
      'GPUImageDenseFeatures',
      'GPUImageFeatureMatch',
      'GPUImageGeometryEstimate',
      'GPUImageMultiviewDepth',
      'GPUImageObjectDetection',
      'GPUImageSegmentAnything',
      'GPUImageSegmentAnything2',
      'GPUImageSkySegmentation',
      'GPUNeuralCellularAutomaton',
      'GPURasterCloudMask',
      'GPURasterEmbeddingChangeClassifier',
      'GPURasterEmbeddingHead',
      'GPURasterEmbeddingLinearProbe',
      'GPURasterGalileoEncoder',
      'GPURasterMonocularDepth',
      'GPURasterNeuralField',
      'GPURasterNeuralTileCodec',
      'GPURasterOpticalFlow',
      'GPURasterPrithviEncoder',
      'GPUSmolVLM',
      'GPUSmolVLMDecodeStep',
      'GPUTesseraNanoEncoder',
      'GPUTinyCLIPEncoder',
      'GPUVideoPointTracking',
      'GPUVideoSegmentAnything',
      'GPUVideoSegmentAnything2'
    ].map(exportName => `${rasterPackage}:${exportName}`)
  ];
  const models = getGPUAnalysisModelCapabilityCatalog();
  const identities = new Set<string>();
  expect(Object.isFrozen(models)).toBe(true);
  expect(models).toHaveLength(expected.length);
  for (const model of models) {
    const operator = getGPUAnalysisOperator(model.operator);
    expect(operator).toMatchObject(model.operator);
    expect(getGPUAnalysisModelCapability(model.operator)).toBe(model);
    expect(getGPUAnalysisModelCapability(model.operator.exportName)).toBe(model);
    expect(Object.isFrozen(model.operator)).toBe(true);
    expect(Object.isFrozen(model.input)).toBe(true);
    for (const route of Object.values(model.routes ?? {})) {
      expect(Object.isFrozen(route.input)).toBe(true);
      expect(Object.isFrozen(route.output)).toBe(true);
    }
    expect(Object.isFrozen(model.memory)).toBe(true);
    identities.add(`${model.operator.package}:${model.operator.exportName}`);
  }
  expect(identities).toEqual(new Set(expected));
  expect(getGPUAnalysisModelCapability('GPUModelTensorInput')).toBeUndefined();
  expect(getGPUAnalysisModelCapability('unknown-model')).toBeUndefined();
  expect(
    getGPUAnalysisModelCapability({
      package: rasterPackage,
      exportName: 'GPUDenseNetwork'
    })
  ).toBeUndefined();
  expect(getGPUAnalysisOperator('GPUDenseNetwork')).toMatchObject({
    package: corePackage,
    exportName: 'GPUDenseNetwork',
    primaryCapability: 'model-fitting-kernels'
  });
  expect(getGPUAnalysisOperator('GPURasterMonocularDepth')).toMatchObject({
    package: rasterPackage,
    exportName: 'GPURasterMonocularDepth',
    primaryCapability: 'raster-monocular-depth'
  });
  const ambiguousName = 'addVisibilityGraphRecipe';
  for (const entryPoint of [
    '@luma-contributors/analysis/gpu-spatial-analysis',
    '@luma-contributors/analysis/gpu-network'
  ] as const) {
    const identity = {package: entryPoint, exportName: ambiguousName};
    expect(getGPUAnalysisOperator(identity)).toMatchObject(identity);
    expect(getGPUAnalysisModelCapability(identity)).toBeUndefined();
  }
  expect(() => getGPUAnalysisOperator(ambiguousName)).toThrow(/ambiguous.*package/i);
  expect(() => getGPUAnalysisModelCapability(ambiguousName)).toThrow(/ambiguous.*package/i);
});

it('checks recorded dense shape limits against construction and the tile budget against both adapter validators', () => {
  const dense = requireModel('GPUDenseNetwork');
  const {view, device} = createKernelAuditContext('model-catalog-dense');
  const layout = getGPUDenseNetworkLayout(2, COMPOSITION_LAYERS);
  const props = {
    rowCount: 6,
    inputWidth: 2,
    layers: COMPOSITION_LAYERS,
    inputs: view('float32', 12),
    parameters: view('float32', 6),
    controls: view('float32', getGPUDenseNetworkControlValues(layout).length),
    output: {predictions: view('float32', 12), status: {complete: view('uint32', 1)}}
  };
  expect(new GPUDenseNetwork(props).layout.parameterCount).toBe(6);
  expect(dense.shapeLimits['inputWidth']).toEqual([1, 1024]);
  expect(dense.shapeLimits['parameterCount']).toEqual([1, 100_000]);
  expect(() => new GPUDenseNetwork({...props, inputWidth: 1025})).toThrow(
    /^dense-network inputWidth must be an integer in \[1, 1024\]/
  );
  expect(() => new GPUDenseNetwork({...props, inputWidth: 400, layers: [{width: 251}]})).toThrow(
    /^dense-network parameterCount must be at most 100000/
  );
  expect(() => new GPUDenseNetwork({...props, parameters: view('float32', 5)})).toThrow(
    /^dense-network parameters must have 6 rows/
  );

  const gradientOutputs = ['backward.parameterGradients', 'backward.inputGradients'];
  expect(
    dense.routes?.['externalAdjoint'].output.filter(port => !port.optional).map(port => port.port)
  ).toEqual(gradientOutputs);
  expect(
    dense.routes?.['supervisedLoss'].output.filter(port => !port.optional).map(port => port.port)
  ).toEqual([...gradientOutputs, 'backward.meanLoss']);
  expect(dense.output.some(port => port.port.startsWith('backward.'))).toBe(false);
  const externalAdjoint = {
    outputGradients: view('float32', 12),
    parameterGradients: view('float32', 6),
    inputGradients: view('float32', 12)
  };
  expect(() => new GPUDenseNetwork({...props, backward: externalAdjoint})).not.toThrow();
  const missingInputGradient = {
    outputGradients: externalAdjoint.outputGradients,
    parameterGradients: externalAdjoint.parameterGradients
  } as NonNullable<GPUDenseNetworkProps['backward']>;
  expect(() => new GPUDenseNetwork({...props, backward: missingInputGradient})).toThrow(
    /^dense-network backward\.inputGradients must be one packed view/
  );

  const model = makeCompositionModel(dense);
  expect(validateGPUModelCapability(model, device, [3, 2], 72)).toMatchObject({
    weightsBytes: 24,
    peakActivationBytes: 48
  });
  expect(() => validateGPUModelCapability(model, device, [4, 2])).toThrow(
    /^model-capability padded tile size\[0\] must be at most 3/
  );
  const source = view('float32', 6);
  expect(
    () =>
      new GPUModelTensorInput({
        device,
        model,
        sourceGrid: COMPOSITION_GRID,
        memoryBudgetBytes: 71,
        bands: [
          {id: 'red', format: 'float32', storage: {kind: 'buffer', values: source}},
          {id: 'nearInfrared', format: 'float32', storage: {kind: 'buffer', values: source}}
        ],
        output: {
          tensor: view('float32', 12),
          validity: view('uint32', 6),
          status: {complete: view('uint32', 1)}
        }
      })
  ).toThrow(
    /^model-tensor-input model\.estimateMemory weightsBytes \+ peakActivationBytes must be at most 71/
  );
});

it('refuses incompatible resolved port wiring before construction', () => {
  const dense = requireModel('GPUDenseNetwork');
  const model = makeCompositionModel(dense);
  const views = {
    inputs: {format: 'float32', length: 12},
    predictions: {format: 'float32', length: 12},
    complete: {format: 'uint32', length: 1}
  } as const;
  expect(() => checkCompositionPorts(dense, model, views)).not.toThrow();

  const wrongInputPath = dense.input.map(port =>
    port.port === 'inputs' ? {...port, port: 'typo'} : port
  );
  const wrongInputFormat = dense.input.map(port =>
    port.port === 'inputs' ? {...port, dtype: 'uint32' as const} : port
  );
  const wrongInputLayout = dense.input.map(port =>
    port.port === 'inputs' ? {...port, layout: 'NCHW' as const} : port
  );
  const wrongPrediction = dense.output.map(port =>
    port.port === 'predictions' ? {...port, dtype: 'uint32' as const} : port
  );
  const missingCertificate = dense.output.filter(port => port.port !== 'status.complete');
  for (const input of [wrongInputPath, wrongInputFormat, wrongInputLayout]) {
    expect(() => checkCompositionPorts({...dense, input}, model, views)).toThrow(
      /compatible inputs/
    );
  }
  expect(() => checkCompositionPorts({...dense, output: wrongPrediction}, model, views)).toThrow(
    /compatible predictions/
  );
  expect(() => checkCompositionPorts({...dense, output: missingCertificate}, model, views)).toThrow(
    /compatible status\.complete/
  );
});

it('keeps joint constraints separate from each model axis maximum', () => {
  const flow = requireModel('GPURasterOpticalFlow');
  expect(flow.shapeLimits['grid.width']).toEqual([64, 512]);
  expect(flow.shapeLimits['pixelCount']).toEqual([1, 65_536]);
  expect(
    resolveRasterOpticalFlowShape({
      grid: {width: 512, height: 64},
      normalization: 'zero-to-one'
    }).pixelCount
  ).toBe(32_768);
  expect(() =>
    resolveRasterOpticalFlowShape({
      grid: {width: 512, height: 136},
      normalization: 'zero-to-one'
    })
  ).toThrow(/^raster-optical-flow grid pixel count must be an integer in \[1, 65536\]/);

  const galileo = requireModel('GPURasterGalileoEncoder');
  expect(galileo.bands['S2_RGB']).toEqual(['B2', 'B3', 'B4']);
  expect(galileo.shapeLimits['patchSize']).toEqual([1, 8]);
  expect(() =>
    resolveGalileoShape({
      model: 'nano',
      grid: {...COMPOSITION_GRID, width: 8, height: 4},
      patchSize: 4,
      timeCount: 1
    })
  ).toThrow(/^raster-galileo-encoder grid.height must equal grid.width/);

  const fourier = requireModel('GPUFourierNeuralOperator');
  expect(fourier.input[0].layout).toBe('NHWC');
  expect(fourier.memory.maximumScratchBytes).toBe(268_435_456);
  expect(() =>
    planFourierNeuralOperator('fourier-neural-operator', {
      grid: COMPOSITION_GRID,
      inputChannelCount: 1,
      hiddenChannelCount: 1,
      outputChannelCount: 1,
      layers: [{modeCountX: 1, modeCountY: 1, activation: 'identity'}]
    })
  ).toThrow(/^fourier-neural-operator grid.width must be a power of two in \[2, 2048\]/);
});

it('derives two planar bands from hand-checkable feature order and calibration', () => {
  expect(evaluateCompositionOnCPU(COMPOSITION_RED, COMPOSITION_NEAR_INFRARED)).toEqual([
    7, 0, 14, 7, 12, 23, 2.5, 9.5, 9.5, 16.5, 19.5, 20.5
  ]);
});
