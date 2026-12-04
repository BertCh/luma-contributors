// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPURasterInterferometricCoherenceParameterValues,
  GPURasterInterferometricCoherence,
  INTERFEROMETRIC_COHERENCE_PARAMETER_LENGTH,
  makeGPURasterBand
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {parameters} from './raster-interferometric-coherence.parameters';
import {drawRaster, makeWorldGrid} from './support/bands';
import {getCellAt} from './support/gestures';

export default defineOperationRun({
  parameters,
  rebuildOn: ['radius'],
  caption: 'Synthetic complex pair with fixed phase rotations, a variable-phase patch and a mask.',
  createInputs({world}) {
    const grid = makeWorldGrid(world, 48);
    const referenceReal = new Float32Array(grid.cellCount);
    const referenceImaginary = new Float32Array(grid.cellCount);
    const secondaryReal = new Float32Array(grid.cellCount);
    const secondaryImaginary = new Float32Array(grid.cellCount);
    const secondaryMask = new Uint32Array(grid.cellCount);
    // Expand the fixed-rotation and partial-support fixtures into one synthetic scene.
    for (let cell = 0; cell < grid.cellCount; cell++) {
      const column = cell % grid.columns;
      const row = Math.floor(cell / grid.columns);
      const x = (column + 0.5) / grid.columns;
      const y = (row + 0.5) / grid.rows;
      const referenceAngle = 0.6 * column + 0.4 * row;
      const amplitude = 0.85 + 0.15 * Math.cos(2 * Math.PI * (x + y));
      const variablePhase = ((x - 0.68) / 0.22) ** 2 + ((y - 0.51) / 0.35) ** 2 < 1;
      const rotation = variablePhase
        ? ((column + 2 * row) % 4) * (Math.PI / 2)
        : x < 0.34 + 0.08 * Math.sin(2 * Math.PI * y)
          ? -0.9
          : 1.4;
      referenceReal[cell] = amplitude * Math.cos(referenceAngle);
      referenceImaginary[cell] = amplitude * Math.sin(referenceAngle);
      secondaryReal[cell] = amplitude * Math.cos(referenceAngle + rotation);
      secondaryImaginary[cell] = amplitude * Math.sin(referenceAngle + rotation);
      secondaryMask[cell] = ((x - 0.22) / 0.12) ** 2 + ((y - 0.72) / 0.15) ** 2 < 1 ? 0 : 1;
    }
    return {
      ...grid,
      referenceReal,
      referenceImaginary,
      secondaryReal,
      secondaryImaginary,
      secondaryMask
    };
  },
  build(builder, inputs, values) {
    const {grid, cellCount} = inputs;
    const referenceReal = builder.upload('reference-real', 'float32', inputs.referenceReal);
    const referenceImaginary = builder.upload(
      'reference-imaginary',
      'float32',
      inputs.referenceImaginary
    );
    const secondaryReal = builder.upload('secondary-real', 'float32', inputs.secondaryReal);
    const secondaryImaginary = builder.upload(
      'secondary-imaginary',
      'float32',
      inputs.secondaryImaginary
    );
    const secondaryMask = builder.upload('secondary-mask', 'uint32', inputs.secondaryMask);
    const calibration = builder.allocate(
      'calibration',
      'float32',
      INTERFEROMETRIC_COHERENCE_PARAMETER_LENGTH
    );
    const magnitude = builder.allocate('magnitude', 'float32', cellCount);
    const validCount = builder.allocate('valid-count', 'uint32', cellCount);
    const validity = builder.allocate('validity', 'uint32', cellCount);
    const phase = builder.allocate('phase', 'float32', cellCount);
    builder.graph.add(
      new GPURasterInterferometricCoherence({
        grid,
        radius: values.radius,
        reference: {
          real: makeGPURasterBand(referenceReal.view, grid, {id: 'reference-real'}),
          imaginary: makeGPURasterBand(referenceImaginary.view, grid, {id: 'reference-imaginary'})
        },
        secondary: {
          real: makeGPURasterBand(secondaryReal.view, grid, {id: 'secondary-real'}),
          imaginary: makeGPURasterBand(secondaryImaginary.view, grid, {
            id: 'secondary-imaginary',
            validity: secondaryMask.view
          })
        },
        parameters: calibration.view,
        output: {
          magnitude: magnitude.view,
          validCount: validCount.view,
          validity: validity.view,
          phase: phase.view
        }
      })
    );
    return {
      outputs: {referenceReal, magnitude, validCount, phase},
      update: current =>
        calibration.write(
          getGPURasterInterferometricCoherenceParameterValues({
            secondaryImaginary: {offset: current['secondaryImaginary.offset']}
          })
        )
    };
  },
  interaction: {
    kind: 'window',
    hint: 'probe a window',
    rest: [0.5, 0.5],
    resolve(pointer, {inputs, outputs, values: {radius}, world, peek}) {
      const {column, row, index} = getCellAt(inputs, world, pointer);
      const [cellWidth, cellHeight] = inputs.cellSize;
      const magnitude = peek(outputs.magnitude)?.[index];
      const pairCount = peek(outputs.validCount)?.[index];
      const phase = peek(outputs.phase)?.[index];
      const coherenceText =
        magnitude !== undefined && Number.isFinite(magnitude) ? magnitude.toFixed(2) : '—';
      const phaseText =
        phase !== undefined && Number.isFinite(phase) ? `${phase.toFixed(2)} rad` : '—';
      return {
        glyphs: [
          {
            shape: 'box',
            minimum: [
              Math.max(0, column - radius) * cellWidth,
              world.height - Math.min(inputs.rows, row + radius + 1) * cellHeight
            ],
            maximum: [
              Math.min(inputs.columns, column + radius + 1) * cellWidth,
              world.height - Math.max(0, row - radius) * cellHeight
            ]
          }
        ],
        readout: `γ ${coherenceText} · ${pairCount ?? '—'} pairs · φ ${phaseText}`
      };
    }
  },
  draw: ({inputs, outputs}) => [
    drawRaster(inputs, outputs.referenceReal, {context: true, ramp: 'diverging', range: [-1, 1]}),
    drawRaster(inputs, outputs.magnitude, {range: [0, 1]})
  ]
});
