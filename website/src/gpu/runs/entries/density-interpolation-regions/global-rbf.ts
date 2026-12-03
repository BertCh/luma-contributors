// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUGlobalRBF,
  GPU_GLOBAL_RBF_PARAMETER_LENGTH,
  getGPUGlobalRBFParameterValues
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {defineOperationRun} from '../../define-run';
import {bindAxes} from '../../interaction';
import {parameters} from './global-rbf.parameters';
import {createRunGrid} from './support/grid';

export default defineOperationRun({
  parameters,
  caption: 'One Gaussian fit across six synthetic observations. The ring radius is 1/epsilon.',
  createInputs({world}) {
    return {
      grid: createRunGrid(world, 36),
      // Extend the headless fixture's two opposing values to a scattered planar layout.
      positions: Float32Array.of(
        0.22 * world.width,
        0.58,
        0.72 * world.width,
        0.58,
        0.4 * world.width,
        0.76,
        0.4 * world.width,
        0.28,
        0.76 * world.width,
        0.24,
        0.84 * world.width,
        0.78
      ),
      observations: Float32Array.of(2, -1, -0.75, 1.1, 0.85, -1.4)
    };
  },
  build(builder, {grid, positions, observations}) {
    const samples = builder.upload('samples', 'float32x2', positions);
    const sampleValues = builder.upload('sample-values', 'float32', observations);
    const queryCount = grid.columns * grid.rows;
    const prediction = builder.allocate('prediction', 'float32', queryCount);
    const parameterBuffer = builder.allocate(
      'parameters',
      'float32',
      GPU_GLOBAL_RBF_PARAMETER_LENGTH
    );
    builder.graph.add(
      new GPUGlobalRBF({
        positions: samples.view,
        values: sampleValues.view,
        queries: builder.upload('queries', 'float32x2', grid.centers).view,
        parameters: parameterBuffer.view,
        output: {
          values: prediction.view,
          validity: builder.allocate('validity', 'uint32', queryCount).view,
          status: {
            code: builder.allocate('code', 'uint32', 1).view,
            complete: builder.allocate('complete', 'uint32', 1).view,
            converged: builder.allocate('converged', 'uint32', 1).view,
            iterationLimitReached: builder.allocate('iteration-limit-reached', 'uint32', 1).view
          }
        }
      })
    );
    return {
      outputs: {prediction, samples, sampleValues},
      update: ({epsilon, smoothing}) =>
        parameterBuffer.write(getGPUGlobalRBFParameterValues({epsilon, smoothing}))
    };
  },
  interaction: bindAxes(parameters, {
    kind: 'pad',
    hint: 'shape the fit',
    x: 'epsilon',
    y: 'smoothing',
    decorate: ({epsilon}, pointer) => ({
      glyphs: [
        {shape: 'ring', at: [pointer.x, pointer.y], radius: 1 / epsilon, dashed: true},
        {shape: 'crosshair', at: [pointer.x, pointer.y]}
      ]
    })
  }),
  draw: ({inputs, outputs}) => [
    {
      layer: 'raster',
      values: outputs.prediction,
      columns: inputs.grid.columns,
      rows: inputs.grid.rows,
      range: [-2, 2],
      ramp: 'diverging',
      smoothing: true
    },
    {
      layer: 'dots',
      context: true,
      positions: outputs.samples,
      values: outputs.sampleValues,
      radius: 5,
      range: [-2, 2],
      ramp: 'diverging'
    }
  ]
});
