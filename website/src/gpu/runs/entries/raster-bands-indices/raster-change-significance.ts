// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUVarianceBandCalibrationParameterValues,
  GPURasterChangeSignificance,
  makeGPURasterBand,
  makeGPURasterMetadata
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {bindAxes} from '../../interaction';
import {parameters} from './raster-change-significance.parameters';

export default defineOperationRun({
  parameters,
  caption: 'Two-sided p-values for two synthetic epochs with supplied covariance.',
  createInputs() {
    const columns = 72;
    const rows = 48;
    const before = new Float32Array(columns * rows);
    const after = new Float32Array(before.length);
    const variances = new Float32Array(before.length);
    for (let cell = 0; cell < before.length; cell++) {
      const x = ((cell % columns) + 0.5) / columns;
      const y = (Math.floor(cell / columns) + 0.5) / rows;
      before[cell] = Math.sin(7 * x + 4 * y) + 0.6 * Math.cos(8 * y - 2 * x);
      const increase = 3 * Math.exp(-26 * ((x - 0.29) ** 2 + (y - 0.36) ** 2));
      const decrease = 2.5 * Math.exp(-30 * ((x - 0.68) ** 2 + (y - 0.64) ** 2));
      after[cell] = before[cell] + increase - decrease + 0.2 * Math.sin(11 * x + 6 * y);
      variances[cell] = 1 + Math.max(0, 0.5 * Math.sin(5 * x - 6 * y));
    }
    return {columns, rows, before, after, variances};
  },
  build(builder, {columns, rows, before, after, variances}) {
    const grid = makeGPURasterMetadata({width: columns, height: rows});
    const cellCount = before.length;
    const beforeMean = builder.upload('before-mean', 'float32', before);
    const afterMean = builder.upload('after-mean', 'float32', after);
    const varianceBand = makeGPURasterBand(
      builder.upload('variance', 'float32', variances).view,
      grid
    );
    const calibration = builder.allocate('after-calibration', 'float32', 6);
    const covariance = builder.allocate('covariance', 'float32', cellCount);
    const covarianceValues = new Float32Array(cellCount);
    const difference = builder.allocate('difference', 'float32', cellCount);
    const variance = builder.allocate('change-variance', 'float32', cellCount);
    const pValue = builder.allocate('p-value', 'float32', cellCount);
    const validity = builder.allocate('validity', 'uint32', cellCount);
    const approximation = builder.allocate('approximation', 'uint32', 1);
    const inputIncomplete = builder.allocate('input-incomplete', 'uint32', 1);
    builder.graph.add(
      new GPURasterChangeSignificance({
        grid,
        before: {
          kind: 'bands',
          mean: makeGPURasterBand(beforeMean.view, grid),
          variance: varianceBand
        },
        after: {
          kind: 'bands',
          mean: makeGPURasterBand(afterMean.view, grid),
          variance: varianceBand,
          calibration: calibration.view
        },
        dependence: {kind: 'covariance', covariance: makeGPURasterBand(covariance.view, grid)},
        output: {
          difference: difference.view,
          variance: variance.view,
          pValue: pValue.view,
          validity: validity.view,
          status: {approximation: approximation.view, inputIncomplete: inputIncomplete.view}
        }
      })
    );
    return {
      outputs: {beforeMean, pValue},
      update: current => {
        covariance.write(covarianceValues.fill(current.covariance));
        calibration.write(
          getGPUVarianceBandCalibrationParameterValues({offset: current.offset}, {})
        );
      }
    };
  },
  interaction: bindAxes(parameters, {
    kind: 'pad',
    hint: 'steer covariance and offset',
    x: 'covariance',
    y: 'offset',
    decorate: (_values, pointer) => ({glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}]})
  }),
  draw: ({inputs: {columns, rows}, outputs}) => [
    {layer: 'raster', values: outputs.beforeMean, columns, rows, range: [-1.6, 1.6], context: true},
    {layer: 'raster', values: outputs.pValue, columns, rows, range: [0, 1]}
  ]
});
