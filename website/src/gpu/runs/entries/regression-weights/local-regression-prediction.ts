// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPULocalRegressionPrediction} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {
  getGPUGeographicallyWeightedRegressionParameterLength,
  getGPUGeographicallyWeightedRegressionParameterValues,
  GPUGeographicallyWeightedRegression
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {defineOperationRun} from '../../define-run';
import {bindAxes} from '../../interaction';
import {parameters} from './local-regression-prediction.parameters';

const COLUMNS = 36;
const ROWS = 24;
const TRAINING_COUNT = 63;

export default defineOperationRun({
  parameters,
  caption: 'Local predictions on a new grid from 63 synthetic observations.',
  createInputs({world}) {
    const positions = new Float32Array(TRAINING_COUNT * 2);
    const displayPositions = new Float32Array(positions.length);
    const predictors = new Float32Array(TRAINING_COUNT);
    const response = new Float32Array(TRAINING_COUNT);
    for (let row = 0; row < TRAINING_COUNT; row++) {
      const x = 0.08 + 0.105 * (row % 9);
      const y = 0.08 + 0.14 * Math.floor(row / 9);
      positions.set([x, y], row * 2);
      displayPositions.set([x * world.width, y], row * 2);
      predictors[row] = Math.sin(11 * x + 3 * y) + Math.cos(8 * y);
      response[row] = (2.4 * x - 1.2) * predictors[row] + 0.8 * Math.sin(6 * y + 3 * x);
    }
    const queries = new Float32Array(COLUMNS * ROWS * 2);
    const queryPredictors = new Float32Array(COLUMNS * ROWS);
    for (let cell = 0; cell < queryPredictors.length; cell++) {
      const x = ((cell % COLUMNS) + 0.5) / COLUMNS;
      const y = 1 - (Math.floor(cell / COLUMNS) + 0.5) / ROWS;
      queries.set([x, y], cell * 2);
      queryPredictors[cell] = Math.sin(11 * x + 3 * y) + Math.cos(8 * y);
    }
    return {positions, displayPositions, predictors, response, queries, queryPredictors};
  },
  build(builder, inputs) {
    const positions = builder.upload('training-positions', 'float32x2', inputs.positions).view;
    const predictors = builder.upload('training-predictors', 'float32', inputs.predictors).view;
    const response = builder.upload('training-response', 'float32', inputs.response);
    const parameterBuffer = builder.allocate(
      'parameters',
      'float32',
      getGPUGeographicallyWeightedRegressionParameterLength(1)
    );
    const selectedBandwidth = builder.allocate('selected-bandwidth', 'float32', 2).view;
    builder.graph.add(
      new GPUGeographicallyWeightedRegression({
        positions,
        predictors,
        predictorCount: 1,
        response: response.view,
        parameters: parameterBuffer.view,
        maximumBandwidthCount: 1,
        refinement: false,
        indexGridSize: false,
        gaussianMode: 'exact',
        output: {
          coefficients: builder.allocate('training-coefficients', 'float32', TRAINING_COUNT * 2)
            .view,
          selectedBandwidth
        }
      })
    );
    const predictions = builder.allocate('predictions', 'float32', COLUMNS * ROWS);
    builder.graph.add(
      new GPULocalRegressionPrediction({
        positions,
        predictors,
        predictorCount: 1,
        queryPositions: builder.upload('query-positions', 'float32x2', inputs.queries).view,
        queryPredictors: builder.upload('query-predictors', 'float32', inputs.queryPredictors).view,
        model: {
          kind: 'gwr',
          response: response.view,
          parameters: parameterBuffer.view,
          selectedBandwidth
        },
        output: {
          predictions: predictions.view,
          validity: builder.allocate('validity', 'uint32', COLUMNS * ROWS).view
        }
      })
    );
    return {
      outputs: {
        predictions,
        response,
        observations: builder.upload('observations', 'float32x2', inputs.displayPositions)
      },
      update: values =>
        parameterBuffer.write(
          getGPUGeographicallyWeightedRegressionParameterValues(
            {
              bandwidths: [values.bandwidths],
              kernel: values.kernel === 0 ? 'gaussian' : 'bisquare'
            },
            1
          )
        )
    };
  },
  interaction: bindAxes(parameters, {
    kind: 'reach',
    hint: 'change bandwidth',
    x: 'bandwidths',
    decorate: (values, _pointer, {world}) => ({
      glyphs: [
        {
          shape: 'line',
          from: [world.width * 0.5, 0.16],
          to: [world.width * 0.5, 0.16 + values.bandwidths],
          dashed: true
        }
      ]
    })
  }),
  draw: ({outputs}) => [
    {
      layer: 'dots',
      context: true,
      positions: outputs.observations,
      values: outputs.response,
      ramp: 'diverging',
      range: [-1.8, 1.8],
      radius: 2.5
    },
    {
      layer: 'raster',
      values: outputs.predictions,
      columns: COLUMNS,
      rows: ROWS,
      ramp: 'diverging',
      range: [-1.8, 1.8],
      smoothing: true,
      alpha: 0.78
    }
  ]
});
