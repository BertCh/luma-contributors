// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPURasterSpectralPoissonParameterValues,
  GPURasterSpectralPoisson,
  GPU_RASTER_SPECTRAL_POISSON_PARAMETER_LENGTH,
  makeGPURasterBand,
  makeGPURasterMetadata
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {bindAxes} from '../../interaction';
import {boundaries, parameters} from './raster-spectral-poisson.parameters';
import {drawRaster} from './support/bands';

export default defineOperationRun({
  parameters,
  rebuildOn: ['boundary'],
  buildCache: boundaries.length,
  caption: 'The same synthetic sources and sinks drive all three edge conditions.',
  createInputs() {
    const columns = 64;
    const rows = 32;
    const cellSize = 1 / 32;
    const grid = makeGPURasterMetadata({width: columns, height: rows, cellSize, origin: [0, 1]});
    // As in the GPU spec, apply the discrete Laplacian to mixed periodic modes on both axes.
    const columnEigenvalue = (4 * Math.sin(Math.PI / columns) ** 2) / cellSize ** 2;
    const rowEigenvalue = (4 * Math.sin(Math.PI / rows) ** 2) / cellSize ** 2;
    const forcing = Float32Array.from({length: columns * rows}, (_, index) => {
      const column = (index % columns) + 0.5;
      const row = Math.floor(index / columns) + 0.5;
      const columnMode = Math.cos((2 * Math.PI * column) / columns);
      const rowMode = Math.sin((2 * Math.PI * row) / rows);
      return (
        columnEigenvalue * columnMode -
        0.5 * rowEigenvalue * rowMode +
        0.25 * (columnEigenvalue + rowEigenvalue) * columnMode * rowMode
      );
    });
    return {grid, columns, rows, forcing};
  },
  build(builder, {grid, forcing}, {boundary}) {
    const input = builder.upload('forcing', 'float32', forcing);
    const values = builder.allocate('solution', 'float32', forcing.length);
    const validity = builder.allocate('validity', 'uint32', forcing.length);
    const controls = builder.allocate(
      'alpha',
      'float32',
      GPU_RASTER_SPECTRAL_POISSON_PARAMETER_LENGTH
    );
    builder.graph.add(
      new GPURasterSpectralPoisson({
        grid,
        input: makeGPURasterBand(input.view, grid),
        boundary: boundaries[boundary],
        parameters: controls.view,
        output: {values: values.view, validity: validity.view}
      })
    );
    return {
      outputs: {input, values},
      update: ({alpha}) => controls.write(getGPURasterSpectralPoissonParameterValues({alpha}))
    };
  },
  interaction: bindAxes(parameters, {
    kind: 'level',
    hint: 'adjust screening',
    x: 'alpha',
    decorate: (_, pointer) => ({glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}]})
  }),
  draw: ({inputs, outputs}) => [
    drawRaster(inputs, outputs.input, {context: true, ramp: 'diverging', range: [-45, 45]}),
    drawRaster(inputs, outputs.values, {ramp: 'diverging', range: [-1.5, 1.5], smoothing: true})
  ]
});
