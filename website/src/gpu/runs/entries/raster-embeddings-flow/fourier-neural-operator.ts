// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUFourierNeuralOperator,
  makeGPURasterMetadata
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {drawRaster} from '../raster-bands-indices/support/bands';
import {
  getCellAt,
  getCellCenter,
  getCurtainX,
  getSwipeResult
} from '../raster-bands-indices/support/gestures';
import {parameters} from './fourier-neural-operator.parameters';

const RASTER = {columns: 64, rows: 32};
const CELL_COUNT = RASTER.columns * RASTER.rows;

export default defineOperationRun({
  parameters,
  rebuildOn: ['layers[0].modeCountX', 'layers[0].modeCountY'],
  caption: 'Swipe from a synthetic periodic field to inference with illustrative weights.',
  createInputs({world}) {
    const {columns, rows} = RASTER;
    const grid = makeGPURasterMetadata({
      width: columns,
      height: rows,
      cellSize: [world.width / columns, world.height / rows],
      origin: [0, world.height]
    });
    const field = Float32Array.from({length: CELL_COUNT}, (_, cell) => {
      const columnPhase = (2 * Math.PI * (cell % columns)) / columns;
      const rowPhase = (2 * Math.PI * Math.floor(cell / columns)) / rows;
      return (
        0.36 * Math.sin(columnPhase + rowPhase) +
        0.18 * Math.cos(2 * columnPhase + rowPhase) +
        0.24 * Math.cos(3 * columnPhase - rowPhase) +
        0.22 * Math.sin(columnPhase + 2 * rowPhase) +
        0.24 * Math.sin(4 * columnPhase) +
        0.22 * Math.cos(3 * rowPhase) +
        0.14 * Math.sin(7 * columnPhase - 6 * rowPhase)
      );
    });
    return {grid, field};
  },
  build(builder, {grid, field}, values) {
    const modeCountX = values['layers[0].modeCountX'];
    const modeCountY = values['layers[0].modeCountY'];
    const spectralWeights = new Float32Array((2 * modeCountY - 1) * modeCountX * 2);
    // The slider range stays below Nyquist on both axes. Imaginary coefficients stay zero.
    for (let row = 0; row < 2 * modeCountY - 1; row++) {
      const rowMode = row < modeCountY ? row : row - (2 * modeCountY - 1);
      for (let columnMode = 0; columnMode < modeCountX; columnMode++) {
        spectralWeights[2 * (row * modeCountX + columnMode)] =
          0.88 / (1 + 0.025 * (rowMode ** 2 + columnMode ** 2));
      }
    }
    const source = builder.upload('input-field', 'float32', field);
    const prediction = builder.allocate('prediction', 'float32', CELL_COUNT);
    const affine = (name: string, weight: number) => ({
      weights: builder.upload(`${name}-weight`, 'float32', Float32Array.of(weight)).view,
      bias: builder.upload(`${name}-bias`, 'float32', Float32Array.of(0)).view
    });
    builder.graph.add(
      new GPUFourierNeuralOperator({
        grid,
        inputChannelCount: 1,
        hiddenChannelCount: 1,
        outputChannelCount: 1,
        layers: [{modeCountX, modeCountY, activation: 'identity'}],
        input: {values: source.view},
        weights: {
          lifting: affine('lifting', 1),
          layers: [
            {
              spectralWeights: builder.upload('spectral-weights', 'float32', spectralWeights).view,
              skip: affine('skip', 0.12)
            }
          ],
          projection: affine('projection', 1)
        },
        output: {
          values: prediction.view,
          validity: builder.allocate('validity', 'uint32', CELL_COUNT).view,
          status: {
            complete: builder.allocate('complete', 'uint32', 1).view,
            approximation: builder.allocate('approximation', 'uint32', 1).view
          }
        }
      })
    );
    return {outputs: {source, prediction}};
  },
  interaction: {
    kind: 'swipe',
    hint: 'compare periodic fields',
    rest: [0.5, 0.5],
    resolve(pointer, {inputs, outputs, world, peek}) {
      const {index, column, row} = getCellAt(RASTER, world, pointer);
      const prediction = peek(outputs.prediction)?.[index];
      const readout =
        prediction === undefined
          ? 'Input | Prediction'
          : `Input ${inputs.field[index].toFixed(2)} | Pred ${prediction.toFixed(2)}`;
      return getSwipeResult(pointer, readout, [
        {shape: 'dot', at: getCellCenter(RASTER, world, column, row)}
      ]);
    }
  },
  draw({outputs, interaction, world}) {
    const curtain = getCurtainX(interaction, world);
    const look = {range: [-1.35, 1.35], ramp: 'diverging', smoothing: true} as const;
    return [
      drawRaster(RASTER, outputs.source, {...look, context: true}),
      drawRaster(RASTER, outputs.prediction, {...look, clip: {side: 'right', x: curtain}})
    ];
  }
});
