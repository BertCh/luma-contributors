// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUModelMaskDecoderParameterValues,
  getGPUModelTensorGeometry,
  GPUModelMaskDecoder,
  type GPUModelCapability
} from '@luma-contributors/analysis/raster-analysis';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {defineOperationRun} from '../../define-run';
import {findParameter, getFractionOf, getParameterAt} from '../../interaction';
import {getRasterCell, getRasterCellCenter} from '../../pick';
import {parameters} from './model-mask-decoder.parameters';

const COLUMNS = 80;
const ROWS = 48;
const CELL_COUNT = COLUMNS * ROWS;
const MODEL_SIZE = [20, 12] as const;
const PREDICTION_SIZE = [11, 6] as const;
const CLASS_NAMES = ['water', 'field', 'forest'] as const;
const TOP_K = 2;
const METHODS = ['nearest', 'bilinear'] as const;
const THRESHOLD = findParameter(parameters, 'confidenceThreshold');
const SOURCE_GRID: GPURasterMetadata = {
  width: COLUMNS,
  height: ROWS,
  affine: [2, 0.4, 400, 0.4, -2, 600],
  pixelInterpretation: 'area',
  coordinateReferenceSystem: {authority: 'local'}
};

// Adapt the translated stride-two fixture using synthetic logits on a larger tile.
const MODEL: GPUModelCapability = {
  id: 'illustrative-mask-logits',
  task: 'land cover segmentation',
  input: {
    bands: [{name: 'source', normalization: {kind: 'min-max', minimum: 0, maximum: 1}}],
    layout: 'NCHW',
    dtype: 'float32',
    tileSize: MODEL_SIZE,
    paddingMultiple: 4,
    padding: 'zero',
    receptiveField: [1, 1],
    recommendedHalo: [0, 0]
  },
  output: {
    kind: 'logit',
    dtype: 'float32',
    layout: 'NCHW',
    outputStride: 2,
    classNames: CLASS_NAMES,
    predictionGrid: {kind: 'explicit', origin: [-2, 0.5], extent: PREDICTION_SIZE}
  },
  weights: {format: 'safetensors'},
  license: 'MIT',
  estimateMemory: () => ({weightsBytes: 0, peakActivationBytes: 0})
};

export default defineOperationRun({
  parameters,
  rebuildOn: ['method'],
  caption: 'Synthetic logits on a translated grid. Muted cells are unknown.',
  createInputs() {
    const [predictionColumns, predictionRows] = PREDICTION_SIZE;
    const predictionCellCount = predictionColumns * predictionRows;
    const [modelColumns, modelRows] = MODEL_SIZE;
    const inputValidity = new Uint32Array(modelColumns * modelRows).fill(1);
    for (let row = 0; row < 3; row++) {
      inputValidity.fill(0, row * modelColumns, row * modelColumns + 3 - row);
    }
    const predictions = new Float32Array(CLASS_NAMES.length * predictionCellCount);
    for (let cell = 0; cell < predictionCellCount; cell++) {
      // Column zero is outside the input footprint and cropped by the decoder.
      const x = ((cell % predictionColumns) - 1) / (predictionColumns - 2);
      const y = Math.floor(cell / predictionColumns) / (predictionRows - 1);
      const riverDistance = Math.abs(x - 0.48 - 0.14 * Math.sin(6.4 * y));
      const landCover = 1.6 * Math.sin(7 * x + 5 * y);
      predictions[cell] = 5.2 - 34 * riverDistance;
      predictions[predictionCellCount + cell] = 2.6 + landCover;
      predictions[2 * predictionCellCount + cell] = 2.6 - landCover;
    }
    const predictionValidity = new Uint32Array(predictionCellCount).fill(1);
    predictionValidity[2 * predictionColumns + 8] = 0;
    return {inputValidity, predictions, predictionValidity};
  },
  build(builder, inputs, values) {
    const {device, graph} = builder;
    const geometry = getGPUModelTensorGeometry(SOURCE_GRID, MODEL, MODEL_SIZE);
    const inputValidity = builder.upload('input-validity', 'uint32', inputs.inputValidity);
    const threshold = builder.allocate('confidence-threshold', 'float32', 1);
    const classIds = builder.allocate('class-ids', 'uint32', CELL_COUNT);
    const topProbabilities = builder.allocate('top-probabilities', 'float32', TOP_K * CELL_COUNT);
    graph.add(
      new GPUModelMaskDecoder({
        device,
        model: MODEL,
        geometry,
        predictions: builder.upload('predictions', 'float32', inputs.predictions).view,
        inputValidity: inputValidity.view,
        predictionValidity: builder.upload(
          'prediction-validity',
          'uint32',
          inputs.predictionValidity
        ).view,
        method: METHODS[values.method],
        topK: TOP_K,
        parameters: threshold.view,
        output: {
          classIds: classIds.view,
          validity: builder.allocate('validity', 'uint32', CELL_COUNT).view,
          topClassIds: builder.allocate('top-class-ids', 'uint32', TOP_K * CELL_COUNT).view,
          topProbabilities: topProbabilities.view,
          status: {complete: builder.allocate('complete', 'uint32', 1).view}
        }
      })
    );
    return {
      outputs: {inputValidity, classIds, topProbabilities},
      update: ({confidenceThreshold}) =>
        threshold.write(getGPUModelMaskDecoderParameterValues({confidenceThreshold}))
    };
  },
  interaction: {
    kind: 'level',
    hint: 'slide confidence cutoff',
    rest: [getFractionOf(THRESHOLD, THRESHOLD.default), 0.5],
    resolve(pointer, {outputs, world, peek}) {
      const confidenceThreshold = getParameterAt(THRESHOLD, pointer.unitX);
      const bounds = [0, 0, world.width, world.height] as const;
      const cell = getRasterCell(COLUMNS, ROWS, bounds, pointer.x, pointer.y);
      const bestProbability = peek(outputs.topProbabilities)?.[cell.index];
      const probabilityReadout =
        bestProbability !== undefined && Number.isFinite(bestProbability)
          ? ` · p ${bestProbability.toFixed(2)}`
          : '';
      return {
        values: {confidenceThreshold},
        glyphs: [
          {
            shape: 'crosshair',
            at: getRasterCellCenter(COLUMNS, ROWS, bounds, cell.column, cell.row)
          }
        ],
        readout: `Cutoff ${confidenceThreshold.toFixed(2)}${probabilityReadout}`
      };
    }
  },
  draw: ({outputs}) => [
    {
      layer: 'raster',
      context: true,
      values: outputs.inputValidity,
      columns: MODEL_SIZE[0],
      rows: MODEL_SIZE[1],
      ramp: 'grey',
      range: [0, 1],
      alpha: 0.25
    },
    {
      layer: 'raster',
      values: outputs.classIds,
      columns: COLUMNS,
      rows: ROWS,
      ramp: 'categorical',
      range: [0, CLASS_NAMES.length - 1]
    }
  ]
});
