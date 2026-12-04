// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPURasterSuperpixelsParameterValues,
  GPU_RASTER_SUPERPIXELS_PARAMETER_LENGTH,
  GPURasterSuperpixels,
  makeGPURasterBand,
  makeGPURasterMetadata
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {bindAxes} from '../../interaction';
import {parameters} from './raster-superpixels.parameters';
import {drawRaster} from './support/bands';

export default defineOperationRun({
  parameters,
  rebuildOn: ['seedSpacing'],
  buildCache: 3,
  caption: 'Raise compactness to favor regular tiles over the stripe boundary.',
  createInputs({world}) {
    // The headless spec's 18 × 18 grayscale fixture has a three-cell bright stripe.
    const columns = 18;
    const rows = 18;
    const features = Float32Array.from({length: columns * rows}, (_, cell) =>
      Number(cell % columns < 3)
    );
    const grid = makeGPURasterMetadata({
      width: columns,
      height: rows,
      cellSize: [world.width / columns, world.height / rows],
      origin: [0, world.height]
    });
    return {columns, rows, features, grid};
  },
  build(builder, inputs, values) {
    const features = builder.upload('features', 'float32', inputs.features);
    const settings = builder.allocate(
      'settings',
      'float32',
      GPU_RASTER_SUPERPIXELS_PARAMETER_LENGTH
    );
    const labels = builder.allocate('labels', 'uint32', inputs.features.length);
    const validity = builder.allocate('validity', 'uint32', inputs.features.length);
    const status = (name: string) => builder.allocate(name, 'uint32', 1).view;
    builder.graph.add(
      new GPURasterSuperpixels({
        grid: inputs.grid,
        bands: [makeGPURasterBand(features.view, inputs.grid, {id: 'features'})],
        seedSpacing: values.seedSpacing,
        parameters: settings.view,
        connectivity: 'none',
        output: {
          labels: labels.view,
          validity: validity.view,
          status: {
            iterationCount: status('iteration-count'),
            converged: status('converged'),
            iterationLimitReached: status('iteration-limit-reached'),
            complete: status('complete'),
            approximation: status('approximation')
          }
        }
      })
    );
    return {
      outputs: {features, labels},
      update: ({compactness}) =>
        settings.write(getGPURasterSuperpixelsParameterValues({compactness}))
    };
  },
  interaction: bindAxes(parameters, {
    kind: 'pad',
    hint: 'adjust compactness',
    x: 'compactness',
    decorate: (_values, pointer, {world}) => ({
      glyphs: [{shape: 'line', from: [pointer.x, 0], to: [pointer.x, world.height]}]
    })
  }),
  draw: ({inputs, outputs}) => [
    drawRaster(inputs, outputs.features, {context: true, range: [0, 1]}),
    drawRaster(inputs, outputs.labels, {ramp: 'categorical', alpha: 0.78})
  ]
});
