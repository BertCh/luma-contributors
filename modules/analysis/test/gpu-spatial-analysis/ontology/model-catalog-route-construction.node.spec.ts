// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {expect, it} from 'vitest';
import {getGPUAnalysisModelCapability} from '../../../src/gpu-spatial-analysis/ontology/model-catalog/index';
import type {ModelPort} from '../../../src/gpu-spatial-analysis/ontology/model-catalog/model-catalog-record';
import {
  GPURasterEmbeddingChangeClassifier,
  type GPURasterEmbeddingChangeClassifierProps
} from '../../../src/raster-analysis/embedding-change-classifier/index';
import {
  getGPURasterEmbeddingHeadLayout,
  GPURasterEmbeddingHead,
  type GPURasterEmbeddingHeadProps
} from '../../../src/raster-analysis/embedding-head/index';
import {
  getGPURasterNeuralFieldLayout,
  GPURasterNeuralField,
  type GPURasterNeuralFieldProps
} from '../../../src/raster-analysis/neural-field/index';
import {
  getSAM2OutputSizes,
  getSAM2WeightLayout,
  GPUImageSegmentAnything2,
  type GPUImageSegmentAnything2EncodeOutput,
  type GPUImageSegmentAnything2Props
} from '../../../src/raster-analysis/segment-anything-2/index';
import {
  getSAM2VideoMemorySizes,
  getSAM2VideoWeightLayout,
  GPUVideoSegmentAnything2,
  type GPUVideoSegmentAnything2Props
} from '../../../src/raster-analysis/segment-anything-2/video/index';
import {
  getBootsTapirWeightLayout,
  GPUVideoPointTracking,
  type GPUVideoPointTrackingProps
} from '../../../src/raster-analysis/video-point-tracking/index';
import {
  createKernelAuditContext,
  type KernelAuditContext
} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {COMPOSITION_GRID} from './model-catalog-composition-reference';

function resolvePorts(exportName: string, routeName?: string) {
  const model = getGPUAnalysisModelCapability(exportName);
  if (!model) throw new Error(`Missing model ${exportName}`);
  const route = routeName === undefined ? undefined : model.routes?.[routeName];
  if (routeName !== undefined && !route)
    throw new Error(`Missing route ${exportName}.${routeName}`);
  return {
    input: [...model.input, ...(route?.input ?? [])],
    output: [...model.output, ...(route?.output ?? [])]
  };
}

/** Lengths and aggregate layouts come from fixture geometry. The catalog alone selects the ports. */
function allocateAdvertisedPorts(
  {view}: KernelAuditContext,
  ports: readonly ModelPort[],
  lengths: Readonly<Record<string, number>>,
  overrides: Readonly<Record<string, (() => unknown) | undefined>> = {}
): Record<string, unknown> {
  expect(new Set(ports.map(port => port.port)).size).toBe(ports.length);
  const result: Record<string, unknown> = {};
  for (const port of ports) {
    const override = overrides[port.port];
    if (port.optional && !override) continue;
    const path = port.port.split('.');
    const name = path.pop()!;
    const container = path.reduce((parent, segment) => {
      parent[segment] ??= {};
      return parent[segment] as Record<string, unknown>;
    }, result);
    if (override) {
      container[name] = override();
    } else {
      if (port.dtype !== 'float32' && port.dtype !== 'uint32') {
        throw new Error(`Unexpected fixture format ${port.dtype} for ${port.port}`);
      }
      const length = lengths[port.port] ?? (port.port.startsWith('status.') ? 1 : undefined);
      if (length === undefined) throw new Error(`Missing fixture length for ${port.port}`);
      container[name] = view(port.dtype, length);
    }
  }
  return result;
}

const GRID = {...COMPOSITION_GRID, coordinateReferenceSystem: undefined};

it.each([
  'fit',
  'decode'
] as const)('constructs neural-field %s from advertised ports alone', mode => {
  const context = createKernelAuditContext(`model-catalog-field-${mode}`);
  const model = {bandCount: 1, hiddenWidths: [3], encoding: {kind: 'siren' as const}};
  const layout = getGPURasterNeuralFieldLayout(model);
  const ports = resolvePorts('GPURasterNeuralField', mode);
  try {
    const input = allocateAdvertisedPorts(
      context,
      ports.input,
      {
        gridParameters: 6,
        denseControls: layout.controlCount,
        initialWeights: layout.parameterCount,
        minibatchParameters: 3,
        adamParameters: 6,
        weights: layout.parameterCount
      },
      {
        bands: () => [
          {
            id: 'field',
            format: 'float32',
            storage: {kind: 'buffer', values: context.view('float32', 6)}
          }
        ]
      }
    );
    const output = allocateAdvertisedPorts(context, ports.output, {
      weights: layout.parameterCount,
      lossHistory: 2,
      values: 6
    });
    const options = mode === 'fit' ? {maximumIterations: 1, batchSize: 4} : {};
    const props = {mode, model, grid: GRID, ...options, ...input, output};
    expect(
      () => new GPURasterNeuralField(props as unknown as GPURasterNeuralFieldProps)
    ).not.toThrow();
  } finally {
    context.device.destroy();
  }
});

const EMBEDDING_HEAD_ROUTES = [
  ['classificationInference', 'inference', {kind: 'classification', dimensions: 2, classCount: 2}],
  ['regressionInference', 'inference', {kind: 'regression', dimensions: 2, bandCount: 2}],
  ['classificationFit', 'fit', {kind: 'classification', dimensions: 2, classCount: 2}],
  ['regressionFit', 'fit', {kind: 'regression', dimensions: 2, bandCount: 2}]
] as const;

it.each(
  EMBEDDING_HEAD_ROUTES
)('constructs embedding-head %s from advertised ports alone', (route, mode, model) => {
  const context = createKernelAuditContext(`model-catalog-head-${route}`);
  const layout = getGPURasterEmbeddingHeadLayout(model);
  const ports = resolvePorts('GPURasterEmbeddingHead', route);
  try {
    const input = allocateAdvertisedPorts(context, ports.input, {
      vectors: 12,
      weights: layout.parameterCount,
      pixelRows: 2,
      initialWeights: layout.parameterCount,
      adamParameters: 6,
      targets: model.kind === 'classification' ? 2 : 4
    });
    const rasterBands = () => [context.view('float32', 6), context.view('float32', 6)];
    const output = allocateAdvertisedPorts(
      context,
      ports.output,
      {
        labels: 6,
        validity: 6,
        weights: layout.parameterCount,
        lossHistory: 2
      },
      {probabilities: rasterBands, values: rasterBands}
    );
    const options = mode === 'fit' ? {maximumIterations: 1} : {};
    const props = {mode, model, grid: GRID, ...options, ...input, output};
    expect(
      () => new GPURasterEmbeddingHead(props as unknown as GPURasterEmbeddingHeadProps)
    ).not.toThrow();
  } finally {
    context.device.destroy();
  }
});

it('constructs change classification with only advertised caller-owned status views', () => {
  const context = createKernelAuditContext('model-catalog-change');
  const ports = resolvePorts('GPURasterEmbeddingChangeClassifier', 'cosineOtsu');
  try {
    const input = allocateAdvertisedPorts(context, ports.input, {before: 6, after: 6});
    const output = allocateAdvertisedPorts(context, ports.output, {
      changeProbability: 3,
      labels: 3,
      validity: 3
    });
    const props = {pixelCount: 3, dimensions: 2, model: {kind: 'cosine-otsu'}, ...input, output};
    expect(
      () =>
        new GPURasterEmbeddingChangeClassifier(
          props as unknown as GPURasterEmbeddingChangeClassifierProps
        )
    ).not.toThrow();
  } finally {
    context.device.destroy();
  }
});

it('constructs point tracking with only advertised caller-owned status views', () => {
  const context = createKernelAuditContext('model-catalog-point-tracking');
  const {device, view} = context;
  Object.assign(device.limits, {
    maxBindGroups: 4,
    maxBindingsPerBindGroup: 1000,
    minStorageBufferOffsetAlignment: 256
  });
  const ports = resolvePorts('GPUVideoPointTracking');
  try {
    const grid = {width: 32, height: 16};
    const frameCount = 3;
    const queryCount = 2;
    const initialGrid = {width: 16, height: 16};
    const weights = Object.fromEntries(
      Object.entries(getBootsTapirWeightLayout().tensors).map(([name, shape]) => [
        name,
        view(
          'float32',
          shape.reduce((product, axis) => product * axis)
        )
      ])
    );
    const input = allocateAdvertisedPorts(context, ports.input, {
      video: grid.width * grid.height * frameCount * 3,
      queries: queryCount * 3
    });
    const rows = frameCount * queryCount;
    const output = allocateAdvertisedPorts(context, ports.output, {
      positions: rows * 2,
      occlusion: rows,
      expectedDistance: rows,
      validity: rows
    });
    const props = {
      grid,
      frameCount,
      queryCount,
      initialGrid,
      refinementGrids: [initialGrid, grid],
      maximumIterations: 0,
      device,
      weights,
      ...input,
      output
    };
    expect(
      () => new GPUVideoPointTracking(props as unknown as GPUVideoPointTrackingProps)
    ).not.toThrow();
  } finally {
    device.destroy();
  }
});

it('constructs SAM 2 image and video routes from their distinct port sets', () => {
  const context = createKernelAuditContext('model-catalog-sam2-image');
  const {device, view} = context;
  const grid = {width: 3, height: 2};
  const sizes = getSAM2OutputSizes(grid, false);
  const makeWeights = (stage: 'encode' | 'decode') =>
    Object.fromEntries(
      Object.entries(getSAM2WeightLayout(stage).groupLengths).map(([name, length]) => [
        name,
        view('float32', length)
      ])
    );
  try {
    const features = (['image', 'video'] as const).map(embeddingMode => {
      const ports = resolvePorts(
        'GPUImageSegmentAnything2',
        embeddingMode === 'image' ? 'encodeImage' : 'encodeVideo'
      );
      const input = allocateAdvertisedPorts(
        context,
        ports.input,
        {},
        {
          image: () =>
            ['red', 'green', 'blue'].map(id => ({
              id,
              format: 'float32',
              storage: {kind: 'buffer', values: view('float32', 6)}
            }))
        }
      );
      const output = allocateAdvertisedPorts(
        context,
        ports.output,
        {embedding: sizes.embedding},
        {
          highResolutionFeatures: () =>
            sizes.highResolutionFeatures.map(length => view('float32', length))
        }
      );
      const props = {
        stage: 'encode',
        embeddingMode,
        device,
        grid,
        weights: makeWeights('encode'),
        ...input,
        output
      };
      expect(
        () => new GPUImageSegmentAnything2(props as unknown as GPUImageSegmentAnything2Props)
      ).not.toThrow();
      return output as unknown as GPUImageSegmentAnything2EncodeOutput;
    });
    const [imageFeatures, videoFeatures] = features;
    const ports = resolvePorts('GPUImageSegmentAnything2', 'decode');
    const input = allocateAdvertisedPorts(
      context,
      ports.input,
      {},
      {
        'features.embedding': () => imageFeatures.embedding,
        'features.highResolutionFeatures': () => imageFeatures.highResolutionFeatures,
        'features.status.complete': () => imageFeatures.status.complete,
        maskPrompt: () => view('float32', 256 ** 2)
      }
    );
    const output = allocateAdvertisedPorts(context, ports.output, {
      lowResolutionLogits: sizes.lowResolutionLogits,
      maskLogits: sizes.maskLogits,
      iou: 1,
      objectScoreLogit: 1
    });
    const props = {
      stage: 'decode',
      multimask: false,
      device,
      grid,
      weights: makeWeights('decode'),
      ...input,
      output
    };
    expect(
      () => new GPUImageSegmentAnything2(props as unknown as GPUImageSegmentAnything2Props)
    ).not.toThrow();

    const memoryCapacity = 1;
    const memorySizes = getSAM2VideoMemorySizes(memoryCapacity);
    function persistentView<Format extends 'float32' | 'uint32'>(
      id: string,
      format: Format,
      length: number
    ) {
      const buffer = context.graph.importBuffer({
        id,
        byteLength: length * 4,
        usage: Buffer.STORAGE
      });
      return context.graph.createDataView(buffer, {format, length});
    }
    for (const stage of ['initialize', 'track'] as const) {
      const videoPorts = resolvePorts('GPUVideoSegmentAnything2', stage);
      const prompt = stage === 'initialize' ? {maskPrompt: () => view('float32', 256 ** 2)} : {};
      const videoInput = allocateAdvertisedPorts(
        context,
        videoPorts.input,
        {parameters: 3},
        {
          'features.embedding': () => videoFeatures.embedding,
          'features.highResolutionFeatures': () => videoFeatures.highResolutionFeatures,
          'features.status.complete': () => videoFeatures.status.complete,
          memory: () => persistentView(`${stage}-memory`, 'float32', memorySizes.memory),
          memoryState: () => persistentView(`${stage}-state`, 'uint32', memorySizes.memoryState),
          ...prompt
        }
      );
      const videoOutput = allocateAdvertisedPorts(context, videoPorts.output, {
        lowResolutionLogits: sizes.lowResolutionLogits,
        maskLogits: sizes.maskLogits,
        iou: 1,
        objectScoreLogit: 1
      });
      const weights = Object.fromEntries(
        Object.entries(getSAM2VideoWeightLayout(stage).groupLengths).map(([name, length]) => [
          name,
          view('float32', length)
        ])
      );
      const videoProps = {
        stage,
        device,
        grid,
        memoryCapacity,
        weights,
        ...videoInput,
        output: videoOutput
      };
      expect(
        () => new GPUVideoSegmentAnything2(videoProps as unknown as GPUVideoSegmentAnything2Props)
      ).not.toThrow();
    }
  } finally {
    device.destroy();
  }
});
