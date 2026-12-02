// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUAcousticWaveFieldParameterValues,
  GPUAcousticWaveField,
  GPU_ACOUSTIC_WAVE_PARAMETER_LENGTH,
  makeGPURasterBand,
  makeGPURasterMetadata
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {bindAxes} from '../../interaction';
import {parameters} from './acoustic-wave.parameters';
import {drawRaster} from './support/bands';

const WAVE_SETTINGS = {
  timeStep: 0.625,
  minimumSoundSpeed: 0.75,
  maximumSoundSpeed: 1,
  maximumFrequency: 0.046875
};

export default defineOperationRun({
  parameters,
  rebuildOn: ['stepCount'],
  buildCache: 5,
  caption: 'A pressure pulse reflects from the grid edge and slows in the medium on the right.',
  createInputs({aspect}) {
    const columns = 61;
    const rows = Math.max(25, Math.min(93, Math.round(columns / aspect)));
    const initialPressure = Float32Array.from({length: columns * rows}, (_, cell) => {
      const horizontal = (cell % columns) - 15;
      const vertical = Math.floor(cell / columns) - (rows - 1) / 2;
      return Math.exp(-(horizontal ** 2 + vertical ** 2) / 162);
    });
    // Adapt the calibrated two-dimensional sound-speed input from the GPU fixture.
    const rawSpeed = Float32Array.from(initialPressure, (_, cell) => (cell % columns < 32 ? 1 : 0));
    return {columns, rows, initialPressure, rawSpeed};
  },
  build(builder, {columns, rows, initialPressure, rawSpeed}, {stepCount}) {
    const grid = makeGPURasterMetadata({width: columns, height: rows, cellSize: 1});
    const cellCount = initialPressure.length;
    const medium = builder.upload('medium', 'float32', rawSpeed);
    const pressure = builder.allocate('pressure', 'float32', cellCount);
    const velocity = builder.allocate('velocity', 'float32x2', cellCount);
    const elapsed = builder.allocate('elapsed', 'uint32', 1);
    const controls = builder.allocate('parameters', 'float32', GPU_ACOUSTIC_WAVE_PARAMETER_LENGTH);
    const status = (name: string) => builder.allocate(name, 'uint32', 1).view;
    builder.graph.add(
      new GPUAcousticWaveField({
        ...WAVE_SETTINGS,
        grid,
        stepCount,
        soundSpeed: makeGPURasterBand(medium.view, grid, {scale: 0.25, offset: 0.75}),
        parameters: controls.view,
        state: {particleVelocity: velocity.view, elapsedStepCount: elapsed.view},
        output: {
          pressure: pressure.view,
          peakPressure: builder.allocate('peak', 'float32', cellCount).view,
          validity: builder.allocate('validity', 'uint32', cellCount).view,
          status: {
            stepCount: status('steps'),
            invalidCount: status('invalid'),
            complete: status('complete'),
            approximation: status('approximation'),
            propagationLimitReached: status('propagation-limit'),
            cursorLimitReached: status('cursor-limit'),
            numericalFailure: status('numerical-failure')
          }
        }
      })
    );
    const initialVelocity = new Float32Array(2 * cellCount);
    const initialElapsed = Uint32Array.of(0);
    return {
      outputs: {medium, pressure},
      update: ({spongeWidth}) => {
        pressure.write(initialPressure);
        velocity.write(initialVelocity);
        elapsed.write(initialElapsed);
        controls.write(getGPUAcousticWaveFieldParameterValues(WAVE_SETTINGS, grid, {spongeWidth}));
      }
    };
  },
  interaction: bindAxes<{columns: number; rows: number}>(parameters, {
    kind: 'pad',
    hint: 'adjust edge absorption',
    x: 'spongeWidth',
    decorate: ({spongeWidth}, pointer, {inputs, world}) => {
      const horizontal = (spongeWidth / inputs.columns) * world.width;
      const vertical = (spongeWidth / inputs.rows) * world.height;
      return {
        glyphs: [
          {shape: 'crosshair', at: [pointer.x, pointer.y]},
          {
            shape: 'box',
            minimum: [horizontal, vertical],
            maximum: [world.width - horizontal, world.height - vertical],
            dashed: true
          }
        ]
      };
    }
  }),
  draw: ({inputs, outputs}) => [
    drawRaster(inputs, outputs.medium, {context: true, range: [0, 1]}),
    drawRaster(inputs, outputs.pressure, {ramp: 'diverging', range: [-0.4, 0.4], smoothing: true})
  ]
});
