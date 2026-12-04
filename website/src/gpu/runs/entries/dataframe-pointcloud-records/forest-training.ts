// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPU_FOREST_INFERENCE_NODE_STRIDE,
  GPU_FOREST_INFERENCE_TREE_STRIDE,
  GPUForestInference,
  GPUForestTraining,
  getGPUForestInferenceParameterLength,
  getGPUForestTrainingParameterValues
} from '@luma-contributors/analysis/dataframe-analysis';
import {defineOperationRun} from '../../define-run';
import {getRasterCell, getRasterCellCenter} from '../../pick';
import {getChartRectangle} from '../../text';
import {parameters} from './forest-training.parameters';

const BIN_COUNT = 8;
const ROW_COUNT = BIN_COUNT ** 2;
const FEATURE_COUNT = 2;
const CLASS_COUNT = 3;
const TREE_COUNT = 3;
const LABEL_PANEL = [0.04, 0.15, 0.48, 0.91] as const;
const PREDICTION_PANEL = [0.52, 0.15, 0.96, 0.91] as const;

export default defineOperationRun({
  parameters,
  createInputs({seed}) {
    const featureBins = new Uint32Array(ROW_COUNT * FEATURE_COUNT);
    const labels = new Uint32Array(ROW_COUNT);
    for (let index = 0; index < ROW_COUNT; index++) {
      const column = index % BIN_COUNT;
      const row = Math.floor(index / BIN_COUNT);
      const missing = column === BIN_COUNT - 1;
      featureBins[index] = missing ? 0xffffffff : column;
      featureBins[ROW_COUNT + index] = row;
      labels[index] = missing ? 2 : Number(column >= 3 && row >= 2 && row <= 5);
    }
    const queryFeatures = Float32Array.from(featureBins, bin =>
      bin < BIN_COUNT ? 2 * bin + 10 : NaN
    );
    const binEdges = Float32Array.from(
      {length: FEATURE_COUNT * (BIN_COUNT - 1)},
      (_, index) => 2 * (index % (BIN_COUNT - 1)) + 11
    );
    return {featureBins, labels, queryFeatures, binEdges, seed};
  },
  rebuildOn: ['maximumDepth', 'bootstrapRowCount'],
  build(builder, inputs, {maximumDepth, bootstrapRowCount}) {
    const nodeCount = TREE_COUNT * (2 ** (maximumDepth + 1) - 1);
    const labels = builder.upload('labels', 'uint32', inputs.labels);
    const modelViews = {
      nodes: builder.allocate('nodes', 'uint32', nodeCount * GPU_FOREST_INFERENCE_NODE_STRIDE).view,
      trees: builder.allocate('trees', 'uint32', TREE_COUNT * GPU_FOREST_INFERENCE_TREE_STRIDE)
        .view,
      leafValues: builder.allocate('leaf-values', 'float32', nodeCount * CLASS_COUNT).view,
      parameters: builder.allocate(
        'inference-parameters',
        'float32',
        getGPUForestInferenceParameterLength(CLASS_COUNT)
      ).view
    };
    const trainer = new GPUForestTraining({
      rowCount: ROW_COUNT,
      featureCount: FEATURE_COUNT,
      binCount: BIN_COUNT,
      outputCount: CLASS_COUNT,
      treeCount: TREE_COUNT,
      maximumDepth,
      bootstrapRowCount,
      featureBins: builder.upload('feature-bins', 'uint32', inputs.featureBins).view,
      binEdges: builder.upload('bin-edges', 'float32', inputs.binEdges).view,
      labels: labels.view,
      parameters: builder.upload(
        'bootstrap-key',
        'uint32',
        getGPUForestTrainingParameterValues(inputs.seed)
      ).view,
      output: {
        ...modelViews,
        status: {
          complete: builder.allocate('complete', 'uint32', 1).view,
          invalidCount: builder.allocate('invalid-count', 'uint32', 1).view
        }
      }
    });
    builder.graph.add(trainer);
    const predictions = builder.allocate('predictions', 'float32', ROW_COUNT);
    const scores = builder.allocate('scores', 'float32', ROW_COUNT * CLASS_COUNT);
    builder.graph.add(
      new GPUForestInference({
        ...modelViews,
        model: trainer.model,
        rowCount: ROW_COUNT,
        featureLayout: 'feature-major',
        features: builder.upload('query-features', 'float32', inputs.queryFeatures).view,
        output: {
          predictions: predictions.view,
          scores: scores.view,
          validity: builder.allocate('validity', 'uint32', ROW_COUNT).view
        }
      })
    );
    return {outputs: {labels, predictions, scores}};
  },
  interaction: {
    kind: 'probe',
    hint: 'inspect a prediction',
    rest: [0.72, 0.45],
    resolve(pointer, {inputs, outputs, world, peek}) {
      const labelBounds = getChartRectangle(world, LABEL_PANEL);
      const predictionBounds = getChartRectangle(world, PREDICTION_PANEL);
      const bounds = pointer.x < world.width / 2 ? labelBounds : predictionBounds;
      const {column, row, index} = getRasterCell(
        BIN_COUNT,
        BIN_COUNT,
        bounds,
        pointer.x,
        pointer.y
      );
      const prediction = peek(outputs.predictions)?.[index];
      const scores = peek(outputs.scores);
      const probability =
        prediction === undefined ? undefined : scores?.[index * CLASS_COUNT + prediction];
      const observed = inputs.labels[index];
      return {
        spotlight: null,
        glyphs: [labelBounds, predictionBounds].map(bounds => ({
          shape: 'crosshair' as const,
          at: getRasterCellCenter(BIN_COUNT, BIN_COUNT, bounds, column, row)
        })),
        readout:
          probability === undefined
            ? `Training label ${observed}`
            : `Label ${observed} → class ${prediction} (${Math.round(probability * 100)}%)`
      };
    }
  },
  draw: ({outputs}) => [
    {
      layer: 'raster',
      context: true,
      values: outputs.labels,
      columns: BIN_COUNT,
      rows: BIN_COUNT,
      range: [0, CLASS_COUNT - 1],
      ramp: 'sequential',
      panel: LABEL_PANEL
    },
    {
      layer: 'raster',
      values: outputs.predictions,
      columns: BIN_COUNT,
      rows: BIN_COUNT,
      range: [0, CLASS_COUNT - 1],
      ramp: 'categorical',
      panel: PREDICTION_PANEL
    }
  ],
  caption: 'Synthetic training labels on the left, forest predictions on the right.'
});
