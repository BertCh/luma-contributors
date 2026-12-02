// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPURasterDiffusionParameterValues,
  GPURasterDiffusion,
  GPU_RASTER_DIFFUSION_PARAMETER_LENGTH,
  makeGPURasterBand,
  makeGPURasterMetadata
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {bindAxes} from '../../interaction';
import {parameters} from './raster-diffusion.parameters';
import {drawRaster} from './support/bands';

export default defineOperationRun({
  parameters,
  caption: 'A Gaussian pulse spreads over 20 time steps with zero-flux edges.',
  createInputs({aspect}) {
    const columns = 49;
    const rows = Math.max(17, Math.min(97, Math.round(columns / aspect)));
    // Match the GPU test's Gaussian shape (variance 9), scaled to a peak of one.
    const initial = Float32Array.from({length: columns * rows}, (_, index) => {
      const horizontal = (index % columns) - (columns - 1) / 2;
      const vertical = Math.floor(index / columns) - (rows - 1) / 2;
      return Math.exp(-(horizontal ** 2 + vertical ** 2) / 18);
    });
    return {columns, rows, initial};
  },
  build(builder, {columns, rows, initial}) {
    const grid = makeGPURasterMetadata({width: columns, height: rows, cellSize: 1});
    const initialField = builder.upload('initial', 'float32', initial);
    const state = builder.upload('state', 'float32', initial);
    const controls = builder.allocate(
      'parameters',
      'float32',
      GPU_RASTER_DIFFUSION_PARAMETER_LENGTH
    );
    builder.graph.add(
      new GPURasterDiffusion({
        grid,
        state: makeGPURasterBand(state.view, grid),
        parameters: controls.view,
        maximumTimeStep: 0.25,
        maximumDiffusivity: 1,
        stepCount: 20,
        output: {
          alternate: builder.allocate('alternate', 'float32', initial.length).view,
          status: {converged: builder.allocate('converged', 'uint32', 1).view}
        }
      })
    );
    return {
      outputs: {initialField, state},
      update: ({timeStep, uniformDiffusivity}) => {
        // Start every comparison from the same pulse because diffusion updates state in place.
        state.write(initial);
        controls.write(getGPURasterDiffusionParameterValues({timeStep, uniformDiffusivity, grid}));
      }
    };
  },
  interaction: bindAxes(parameters, {
    kind: 'pad',
    hint: 'adjust diffusion',
    x: 'timeStep',
    y: 'uniformDiffusivity',
    decorate: (_, pointer) => ({glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}]})
  }),
  draw: ({inputs, outputs}) => [
    drawRaster(inputs, outputs.initialField, {context: true, range: [0, 1], smoothing: true}),
    drawRaster(inputs, outputs.state, {range: [0, 1], smoothing: true})
  ]
});
