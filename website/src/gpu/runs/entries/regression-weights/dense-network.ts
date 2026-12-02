// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUDenseNetworkControlValues,
  getGPUDenseNetworkLayout,
  GPUDenseNetwork,
  initializeGPUDenseNetworkParameters
} from '@luma-contributors/analysis/analysis-core';
import {defineOperationRun} from '../../define-run';
import {bindAxes} from '../../interaction';
import {parameters} from './dense-network.parameters';

const INPUT_WIDTH = 2;
const LAYERS = [
  {width: 12, activation: 'sine', layerNorm: true},
  {width: 1, activation: 'tanh'}
] as const;
const LAYOUT = getGPUDenseNetworkLayout(INPUT_WIDTH, LAYERS);

export default defineOperationRun({
  parameters,
  caption: 'The two input features are grid coordinates. Color shows the network prediction.',
  createInputs({seed}) {
    const columns = 80;
    const rows = 48;
    const features = new Float32Array(columns * rows * INPUT_WIDTH);
    for (let row = 0; row < rows; row++) {
      for (let column = 0; column < columns; column++) {
        const offset = (row * columns + column) * INPUT_WIDTH;
        features[offset] = (2 * (column + 0.5)) / columns - 1;
        features[offset + 1] = 1 - (2 * (row + 0.5)) / rows;
      }
    }
    const weights = initializeGPUDenseNetworkParameters(LAYOUT, [seed >>> 0, 12], {
      scheme: 'glorot'
    });
    return {columns, rows, features, weights};
  },
  build(builder, {columns, rows, features, weights}) {
    const rowCount = columns * rows;
    const inputs = builder.upload('inputs', 'float32', features);
    const model = builder.upload('model', 'float32', weights);
    const controls = builder.upload('controls', 'float32', getGPUDenseNetworkControlValues(LAYOUT));
    const predictions = builder.allocate('predictions', 'float32', rowCount);
    const complete = builder.allocate('complete', 'uint32', 1);
    builder.graph.add(
      new GPUDenseNetwork({
        rowCount,
        inputWidth: INPUT_WIDTH,
        layers: LAYERS,
        inputs: inputs.view,
        parameters: model.view,
        controls: controls.view,
        output: {predictions: predictions.view, status: {complete: complete.view}}
      })
    );
    return {
      outputs: {predictions},
      update: ({sineFrequencies, layerNormEpsilons}) => {
        controls.write(
          getGPUDenseNetworkControlValues(LAYOUT, {
            sineFrequencies: [sineFrequencies, 30],
            layerNormEpsilons: [layerNormEpsilons, 1e-5]
          })
        );
      }
    };
  },
  interaction: bindAxes(parameters, {
    kind: 'pad',
    hint: 'tune the layer',
    x: 'sineFrequencies',
    y: 'layerNormEpsilons',
    decorate: (_values, pointer) => ({glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}]})
  }),
  draw: ({inputs: {columns, rows}, outputs}) => [
    {
      layer: 'raster',
      values: outputs.predictions,
      columns,
      rows,
      ramp: 'diverging',
      range: [-1, 1],
      smoothing: true
    }
  ]
});
