// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getGPUVariogramParameterValues} from '@luma-contributors/analysis/dataframe-analysis';
import {addRegressionKrigingRecipe} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {defineOperationRun} from '../../define-run';
import {getRasterCell, getRasterCellCenter} from '../../pick';
import {parameters} from './regression-kriging-recipe.parameters';

const COLUMNS = 40;
const ROWS = 24;
const QUERY_BOUNDS = [-0.25, -1.25, 3.75, 1.25] as const;
const MODELS = ['spherical', 'exponential', 'gaussian'] as const;

export default defineOperationRun({
  parameters,
  rebuildOn: ['neighborCount', 'model'],
  caption: 'Four synthetic samples. Color shows the prediction and hover reads residual variance.',
  createInputs({world}) {
    // Retain the two-predictor Gaussian fixture's four sites, design and responses.
    const samplePositions = new Float32Array([0, 0, 2, 0, 3, 0, 1, 0]);
    const predictors = new Float32Array([1, 1, 1, -1, -1, 1, -1, -1]);
    const response = new Float32Array([7, 11, 1, 9]);
    const bounds = [0, 0, world.width, world.height] as const;
    const queryWidth = QUERY_BOUNDS[2] - QUERY_BOUNDS[0];
    const displayPositions = Float32Array.from(samplePositions, (coordinate, index) =>
      index % 2 === 0
        ? ((coordinate - QUERY_BOUNDS[0]) / queryWidth) * world.width
        : world.height / 2
    );
    const queries = new Float32Array(COLUMNS * ROWS * 2);
    const queryPredictors = new Float32Array(queries.length);
    for (let index = 0; index < COLUMNS * ROWS; index++) {
      const [east, north] = getRasterCellCenter(
        COLUMNS,
        ROWS,
        QUERY_BOUNDS,
        index % COLUMNS,
        Math.floor(index / COLUMNS)
      );
      queries.set([east, north], index * 2);
      // Extend the two covariates between the training sites using their matching functions.
      queryPredictors.set([Math.cos(Math.PI * east), (east - 1.5) ** 2 - 1.25], index * 2);
    }
    return {
      samplePositions,
      predictors,
      response,
      bounds,
      displayPositions,
      queries,
      queryPredictors
    };
  },
  build(builder, inputs, values) {
    const queryCount = COLUMNS * ROWS;
    const response = builder.upload('response', 'float32', inputs.response);
    const prediction = builder.allocate('prediction', 'float32', queryCount);
    const variance = builder.allocate('variance', 'float32', queryCount);
    const validity = builder.allocate('validity', 'uint32', queryCount);
    addRegressionKrigingRecipe(builder.graph, {
      positions: builder.upload('sample-positions', 'float32x2', inputs.samplePositions).view,
      queries: builder.upload('queries', 'float32x2', inputs.queries).view,
      predictors: builder.upload('predictors', 'float32', inputs.predictors).view,
      queryPredictors: builder.upload('query-predictors', 'float32', inputs.queryPredictors).view,
      observations: response.view,
      predictorCount: 2,
      covariance: builder.upload(
        'variogram-parameters',
        'float32',
        getGPUVariogramParameterValues({bounds: [-1, -1, 4, 1], maximumDistance: 3.5})
      ).view,
      gridSize: [2, 2],
      lagCount: 3,
      weighting: 'none',
      rangeSteps: 3,
      maximumIterations: 0,
      model: MODELS[values.model],
      neighborCount: values.neighborCount,
      output: {values: prediction.view, variance: variance.view, validity: validity.view}
    });
    const positions = builder.upload('display-positions', 'float32x2', inputs.displayPositions);
    return {outputs: {prediction, variance, validity, positions, response}};
  },
  interaction: {
    kind: 'probe',
    hint: 'probe a prediction',
    rest: [0.52, 0.42],
    resolve(pointer, {inputs, outputs, peek}) {
      const {index, column, row} = getRasterCell(
        COLUMNS,
        ROWS,
        inputs.bounds,
        pointer.x,
        pointer.y
      );
      const at = getRasterCellCenter(COLUMNS, ROWS, inputs.bounds, column, row);
      const prediction = peek(outputs.prediction)?.[index];
      const variance = peek(outputs.variance)?.[index];
      const validity = peek(outputs.validity)?.[index];
      return {
        glyphs: [{shape: 'crosshair', at}],
        readout:
          validity === 0
            ? 'Invalid prediction'
            : prediction !== undefined && variance !== undefined && validity === 1
              ? `Prediction ${prediction.toFixed(2)} · Var ${variance.toFixed(2)}`
              : 'Reading prediction and variance'
      };
    }
  },
  draw: ({outputs}) => [
    {
      layer: 'raster',
      values: outputs.prediction,
      columns: COLUMNS,
      rows: ROWS,
      range: [0, 14],
      smoothing: true
    },
    {
      layer: 'dots',
      context: true,
      positions: outputs.positions,
      values: outputs.response,
      range: [0, 14],
      radius: 5
    }
  ]
});
