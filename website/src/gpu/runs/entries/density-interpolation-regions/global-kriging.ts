// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUGlobalKrigingParameterValues,
  GPUGlobalKriging,
  GPU_GLOBAL_KRIGING_PARAMETER_LENGTH
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {defineOperationRun} from '../../define-run';
import {bindAxes} from '../../interaction';
import {parameters} from './global-kriging.parameters';

const COLUMNS = 32;
const ROWS = 20;
const QUERY_COUNT = COLUMNS * ROWS;

export default defineOperationRun({
  parameters,
  caption: 'One spherical covariance fit across six synthetic sites. The ring shows the range.',
  createInputs({world}) {
    const queries = new Float32Array(QUERY_COUNT * 2);
    for (let query = 0; query < QUERY_COUNT; query++) {
      queries[query * 2] = ((query % COLUMNS) + 0.5) * (world.width / COLUMNS);
      queries[query * 2 + 1] =
        world.height - (Math.floor(query / COLUMNS) + 0.5) * (world.height / ROWS);
    }
    // Extend the headless fixture's vertical pair into a sparse chain of sites.
    return {
      queries,
      positions: Float32Array.of(
        0.22 * world.width,
        0.6,
        0.22 * world.width,
        0.4,
        0.38 * world.width,
        0.51,
        0.54 * world.width,
        0.43,
        0.69 * world.width,
        0.57,
        0.82 * world.width,
        0.41
      ),
      observations: Float32Array.of(7, 0.5, 3, 0, 9, 0.75, 1, 0.25, 8, 0.5, 2, 0.25)
    };
  },
  build(builder, {positions, observations, queries}) {
    const samples = builder.upload('samples', 'float32x2', positions);
    const prediction = builder.allocate('prediction', 'float32', QUERY_COUNT);
    const model = builder.allocate('parameters', 'float32', GPU_GLOBAL_KRIGING_PARAMETER_LENGTH);
    builder.graph.add(
      new GPUGlobalKriging({
        positions: samples.view,
        observations: builder.upload('observations', 'float32x2', observations).view,
        queries: builder.upload('queries', 'float32x2', queries).view,
        parameters: model.view,
        samplePairCapacity: samples.length * (samples.length - 1),
        queryPairCapacity: samples.length * QUERY_COUNT,
        maximumIterations: 12,
        toleranceSquared: 1e-8,
        output: {
          values: prediction.view,
          validity: builder.allocate('validity', 'uint32', QUERY_COUNT).view,
          residualSquared: builder.allocate('residual-squared', 'float32', 1).view,
          status: {
            code: builder.allocate('code', 'uint32', 1).view,
            complete: builder.allocate('complete', 'uint32', 1).view,
            converged: builder.allocate('converged', 'uint32', 1).view,
            iterationLimitReached: builder.allocate('iteration-limit-reached', 'uint32', 1).view,
            candidateOverflow: builder.allocate('candidate-overflow', 'uint32', 1).view
          }
        }
      })
    );
    return {
      outputs: {prediction, samples},
      update: ({range, mean}) =>
        model.write(
          getGPUGlobalKrigingParameterValues({
            covariance: {model: 'spherical', range, sill: 2, nugget: 0.5},
            mean
          })
        )
    };
  },
  interaction: bindAxes(parameters, {
    kind: 'pad',
    hint: 'adjust range and mean',
    x: 'range',
    y: 'mean',
    decorate: ({range}, pointer) => ({
      glyphs: [{shape: 'ring', at: [pointer.x, pointer.y], radius: range, dashed: true}]
    })
  }),
  draw: ({outputs}) => [
    {layer: 'dots', context: true, positions: outputs.samples, radius: 5},
    {
      layer: 'raster',
      values: outputs.prediction,
      columns: COLUMNS,
      rows: ROWS,
      range: [0, 10],
      alpha: 0.8,
      smoothing: true
    }
  ]
});
