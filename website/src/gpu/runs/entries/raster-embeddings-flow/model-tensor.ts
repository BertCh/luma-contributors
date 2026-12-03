// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUNeuralConvolution} from '@luma-contributors/analysis/analysis-core';
import {
  getGPUModelTensorGeometry,
  GPUModelTensorInput,
  GPUModelTensorOutput,
  type GPUModelCapability,
  type GPUModelTensorSize
} from '@luma-contributors/analysis/raster-analysis';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {defineOperationRun} from '../../define-run';
import {parameters} from './model-tensor.parameters';

const COLUMNS = 65;
const ROWS = 49;
const CELL_COUNT = COLUMNS * ROWS;
const MODEL_SIZES = [
  [65, 49],
  [33, 25],
  [17, 13]
] as const satisfies readonly GPUModelTensorSize[];
const METHODS = ['nearest', 'bilinear'] as const;
const SOURCE_GRID: GPURasterMetadata = {
  width: COLUMNS,
  height: ROWS,
  affine: [2, 0.4, 400, 0.4, -2, 600],
  pixelInterpretation: 'area'
};

export default defineOperationRun({
  parameters,
  rebuildOn: ['modelSize', 'method'],
  caption: 'Synthetic bands restored to the source grid using deterministic illustrative weights.',
  createInputs() {
    const red = new Float32Array(CELL_COUNT);
    const near = new Float32Array(CELL_COUNT);
    for (let index = 0; index < CELL_COUNT; index++) {
      const x = (index % COLUMNS) / (COLUMNS - 1);
      const y = Math.floor(index / COLUMNS) / (ROWS - 1);
      const river = Math.abs(x - 0.48 - 0.13 * Math.sin(7 * y));
      const field = (Math.floor(16 * x + 4 * y) + Math.floor(13 * y)) % 2;
      red[index] = river < 0.045 ? 0.06 : 0.34 + 0.27 * field + 0.22 * y;
      near[index] = river < 0.08 ? 0.05 : 0.72 - 0.35 * field + 0.18 * x;
    }
    const weights = Float32Array.from({length: 18}, (_, index) => (index < 9 ? 0.7 : 0.3) / 9);
    return {red, near, weights};
  },
  build(builder, inputs, values) {
    const {device, graph} = builder;
    const model: GPUModelCapability = {
      id: 'illustrative-stride-two-filter',
      task: 'dense regression',
      input: {
        bands: [
          {name: 'near', normalization: {kind: 'min-max', minimum: 0, maximum: 1}},
          {name: 'red', normalization: {kind: 'mean-std', mean: 0.1, standardDeviation: 0.9}}
        ],
        layout: 'NCHW',
        dtype: 'float32',
        tileSize: [68, 52],
        paddingMultiple: 4,
        padding: 'reflect',
        receptiveField: [3, 3],
        recommendedHalo: [1, 1]
      },
      output: {
        kind: 'regression',
        dtype: 'float32',
        layout: 'NCHW',
        outputStride: 2,
        bandNames: ['filtered'],
        predictionGrid: {
          kind: 'explicit',
          origin: [0, 0],
          extent: ([width, height]) => [Math.ceil(width / 2), Math.ceil(height / 2)]
        }
      },
      weights: {format: 'safetensors'},
      license: 'MIT',
      estimateMemory: ([width, height]) => ({
        weightsBytes: inputs.weights.byteLength,
        peakActivationBytes: width * height * 12
      })
    };
    const modelSize = MODEL_SIZES[values.modelSize];
    const geometry = getGPUModelTensorGeometry(SOURCE_GRID, model, modelSize);
    const {width, height} = geometry.tensorGrid;
    const source = builder.upload('red', 'float32', inputs.red);
    const near = builder.upload('near', 'float32', inputs.near);
    const tensor = builder.allocate('tensor', 'float32', geometry.tensorWordCount);
    const inputValidity = builder.allocate('input-validity', 'uint32', width * height);
    const prediction = builder.allocate('prediction', 'float32', geometry.predictionWordCount);
    const predictionComplete = builder.allocate('prediction-complete', 'uint32', 1);
    const restored = builder.allocate('restored', 'float32', CELL_COUNT);
    graph.add(
      new GPUModelTensorInput({
        device,
        model,
        sourceGrid: SOURCE_GRID,
        modelSize,
        method: METHODS[values.method],
        bands: [
          {id: 'red', format: 'float32', storage: {kind: 'buffer', values: source.view}},
          {id: 'near', format: 'float32', storage: {kind: 'buffer', values: near.view}}
        ],
        output: {
          tensor: tensor.view,
          validity: inputValidity.view,
          status: {complete: builder.allocate('input-complete', 'uint32', 1).view}
        }
      })
    );
    graph.add(
      new GPUNeuralConvolution({
        device,
        shape: {
          batchSize: 1,
          inputChannels: model.input.bands.length,
          outputChannels: 1,
          inputWidth: width,
          inputHeight: height,
          kernelWidth: 3,
          kernelHeight: 3,
          strideX: 2,
          strideY: 2,
          paddingX: 1,
          paddingY: 1
        },
        input: tensor.view,
        weights: {
          format: 'float32',
          values: builder.upload('weights', 'float32', inputs.weights).view
        },
        output: {values: prediction.view, status: {complete: predictionComplete.view}}
      })
    );
    graph.add(
      new GPUModelTensorOutput({
        device,
        model,
        geometry,
        predictions: prediction.view,
        inputValidity: inputValidity.view,
        predictionStatus: {complete: predictionComplete.view},
        output: {
          values: restored.view,
          validity: builder.allocate('restored-validity', 'uint32', CELL_COUNT).view,
          status: {complete: builder.allocate('restored-complete', 'uint32', 1).view}
        }
      })
    );
    return {outputs: {source, restored}};
  },
  interaction: {
    kind: 'swipe',
    hint: 'compare input and output',
    rest: [0.5, 0.5],
    resolve: (pointer, {values}) => ({
      curtain: pointer.x,
      glyphs: [{shape: 'curtain', x: pointer.x}],
      readout: `red band | ${METHODS[values.method]} input resize`
    })
  },
  draw: ({outputs, interaction, world}) => {
    const curtain = interaction.curtain ?? world.width / 2;
    const raster = {layer: 'raster', columns: COLUMNS, rows: ROWS, range: [0, 1]} as const;
    return [
      {...raster, values: outputs.source, context: true, clip: {side: 'left', x: curtain}},
      {...raster, values: outputs.restored, clip: {side: 'right', x: curtain}}
    ];
  }
});
