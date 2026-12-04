// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPURasterGaussianExceedanceParameterValues,
  getGPUVarianceBandCalibrationParameterValues,
  GPURasterGaussianExceedance,
  makeGPURasterBand,
  makeGPURasterMetadata
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {bindAxes} from '../../interaction';
import {parameters} from './raster-gaussian-exceedance.parameters';

export default defineOperationRun({
  parameters,
  caption: 'Strict exceedance on a synthetic mean and variance grid.',
  createInputs() {
    const columns = 72;
    const rows = 48;
    const means = new Float32Array(columns * rows);
    const variances = new Float32Array(means.length);
    for (let cell = 0; cell < means.length; cell++) {
      const x = ((cell % columns) + 0.5) / columns;
      const y = (Math.floor(cell / columns) + 0.5) / rows;
      means[cell] = 1.35 * Math.sin(6 * x - 4 * y) + 0.8 * Math.cos(9 * y + 3 * x);
      variances[cell] = x > 0.82 ? 0 : 0.3 + 0.85 * y;
    }
    return {columns, rows, means, variances};
  },
  build(builder, {columns, rows, means, variances}) {
    const grid = makeGPURasterMetadata({width: columns, height: rows});
    const mean = builder.upload('mean', 'float32', means);
    const variance = builder.upload('variance', 'float32', variances);
    const threshold = builder.allocate('threshold', 'float32', 1);
    const calibration = builder.allocate('calibration', 'float32', 6);
    const probability = builder.allocate('probability', 'float32', means.length);
    const validity = builder.allocate('validity', 'uint32', means.length);
    const approximation = builder.allocate('approximation', 'uint32', 1);
    const inputIncomplete = builder.allocate('input-incomplete', 'uint32', 1);
    builder.graph.add(
      new GPURasterGaussianExceedance({
        grid,
        input: {
          kind: 'bands',
          mean: makeGPURasterBand(mean.view, grid),
          variance: makeGPURasterBand(variance.view, grid),
          calibration: calibration.view
        },
        parameters: threshold.view,
        output: {
          probability: probability.view,
          validity: validity.view,
          status: {approximation: approximation.view, inputIncomplete: inputIncomplete.view}
        }
      })
    );
    return {
      outputs: {mean, probability},
      update: current => {
        threshold.write(getGPURasterGaussianExceedanceParameterValues(current.threshold));
        calibration.write(getGPUVarianceBandCalibrationParameterValues({}, {scale: current.scale}));
      }
    };
  },
  interaction: bindAxes(parameters, {
    kind: 'pad',
    hint: 'steer threshold and scale',
    x: 'threshold',
    y: 'scale',
    decorate: (_values, pointer) => ({glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}]})
  }),
  draw: ({inputs: {columns, rows}, outputs}) => [
    {layer: 'raster', values: outputs.mean, columns, rows, range: [-2.2, 2.2], context: true},
    {layer: 'raster', values: outputs.probability, columns, rows, range: [0, 1]}
  ]
});
