// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPURasterNeuralFieldGridParameterValues,
  GPURasterNeuralField,
  initializeGPURasterNeuralField,
  type GPURasterNeuralFieldModel
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun, type RasterRunLayer} from '../../define-run';
import {parameters} from './raster-neural-field.parameters';
import {drawRaster} from './support/bands';

const SOURCE = {columns: 12, rows: 8};
const DESTINATION = {columns: 72, rows: 48};
const COMPARISON_LOOK = {
  ramp: 'sequential',
  alpha: 1,
  range: [0, 1]
} satisfies Partial<RasterRunLayer>;
const MODEL: GPURasterNeuralFieldModel = {
  bandCount: 1,
  hiddenWidths: [],
  encoding: {kind: 'fourier', frequencyCount: 12}
};

function makeGrid({columns, rows}: typeof SOURCE) {
  return {
    width: columns,
    height: rows,
    affine: [2 / columns, 0, -1, 0, -2 / rows, 1] as const,
    pixelInterpretation: 'area' as const
  };
}

export default defineOperationRun({
  parameters,
  rebuildOn: ['maximumIterations', 'batchSize'],
  caption:
    'Seeded illustrative weights are fitted to synthetic samples and decoded on a finer grid.',
  createInputs() {
    const {columns, rows} = SOURCE;
    const samples = Float32Array.from({length: columns * rows}, (_, cell) => {
      const column = (2 * (cell % columns) + 1) / columns - 1;
      const row = (2 * Math.floor(cell / columns) + 1) / rows - 1;
      return 0.1 + 0.75 * Math.exp(-4.4 * ((column - 0.11) ** 2 + (row + 0.13) ** 2));
    });
    const initialization = initializeGPURasterNeuralField(MODEL, {
      seed: [92, 19],
      frequencyScale: 0.53
    });
    return {
      samples,
      ...initialization,
      initialWeights: initialization.initialWeights.map(weight => weight * 0.15)
    };
  },
  build(builder, inputs, {maximumIterations, batchSize}) {
    const grid = makeGrid(SOURCE);
    const destination = makeGrid(DESTINATION);
    const source = builder.upload('source', 'float32', inputs.samples);
    const denseControls = builder.upload('dense-controls', 'float32', inputs.denseControls).view;
    const frequencies =
      inputs.frequencies && builder.upload('frequencies', 'float32', inputs.frequencies).view;
    const weights = builder.allocate('weights', 'float32', inputs.initialWeights.length).view;
    const word = (id: string) => builder.allocate(id, 'uint32', 1).view;
    const fitComplete = word('fit-complete');
    const gridView = (id: string, target: typeof grid) =>
      builder.upload(id, 'float32', getGPURasterNeuralFieldGridParameterValues(target, grid)).view;
    builder.graph.add(
      new GPURasterNeuralField({
        id: 'fit',
        mode: 'fit',
        grid,
        model: MODEL,
        gridParameters: gridView('fit-grid', grid),
        denseControls,
        frequencies,
        maximumIterations,
        batchSize,
        bands: [{id: 'source', format: 'float32', storage: {kind: 'buffer', values: source.view}}],
        initialWeights: builder.upload('initial-weights', 'float32', inputs.initialWeights).view,
        minibatchParameters: builder.upload('minibatch', 'uint32', inputs.minibatchParameters).view,
        // Adam controls: learning rate, beta1, beta2, epsilon, tolerance, skip zero gradient.
        adamParameters: builder.upload(
          'adam',
          'float32',
          Float32Array.of(0.025, 0.9, 0.999, 1e-8, 0, 0)
        ).view,
        output: {
          weights,
          lossHistory: builder.allocate('loss', 'float32', maximumIterations + 1).view,
          status: {
            complete: fitComplete,
            approximation: word('fit-approximation'),
            converged: word('converged'),
            iterationCount: word('iterations'),
            iterationLimitReached: word('limit'),
            invalidCount: word('invalid')
          }
        }
      })
    );
    const predictions = builder.allocate(
      'predictions',
      'float32',
      destination.width * destination.height
    );
    builder.graph.add(
      new GPURasterNeuralField({
        id: 'decode',
        mode: 'decode',
        grid: destination,
        model: MODEL,
        gridParameters: gridView('decode-grid', destination),
        denseControls,
        frequencies,
        weights,
        fitComplete,
        output: {
          values: predictions.view,
          status: {complete: word('decode-complete'), approximation: word('decode-approximation')}
        }
      })
    );
    return {outputs: {source, predictions}};
  },
  interaction: {
    kind: 'swipe',
    hint: 'compare the fit',
    rest: [0.4, 0.5],
    resolve: pointer => ({
      curtain: pointer.x,
      glyphs: [{shape: 'curtain', x: pointer.x}],
      readout: 'Training samples | fitted field'
    })
  },
  draw: ({outputs, interaction, world}) => {
    const curtain = interaction.curtain ?? 0.4 * world.width;
    return [
      drawRaster(SOURCE, outputs.source, {
        ...COMPARISON_LOOK,
        clip: {side: 'left', x: curtain}
      }),
      drawRaster(DESTINATION, outputs.predictions, {
        ...COMPARISON_LOOK,
        clip: {side: 'right', x: curtain},
        smoothing: true
      })
    ];
  }
});
