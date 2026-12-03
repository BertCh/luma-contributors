// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// GPULineIntegralConvolution on the GFS Helene wind field: every output pixel averages white noise along
// its streamline for stepCount steps each way, so the noise smears into the flow. The raster it
// wrote (values) is drawn as light streaks over the field speed (speeds, also its output).

import {
  getGPULineIntegralConvolutionParameterValues,
  getGPULineIntegralConvolutionUint32ParameterValues,
  GPULineIntegralConvolution,
  GPU_LINE_INTEGRAL_CONVOLUTION_PARAMETER_LENGTH,
  GPU_LINE_INTEGRAL_CONVOLUTION_UINT32_PARAMETER_LENGTH,
  makeGPURasterMetadata
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {getDisplayRasterRows} from '../../inputs';
import {findParameter, formatNumber, getFractionOf, getParameterAt} from '../../interaction';
import {parameters} from './line-integral-convolution.parameters';
import {createWindField} from './shared/vector-field';

const OUTPUT_SCALE = 2;

export default defineOperationRun({
  parameters,
  caption: 'White noise smeared along the flow reveals eddies and saddles.',
  // The raster layer draws row zero at the top, matching the north-up output grid.
  createInputs: context =>
    createWindField(context, 'north-first', getDisplayRasterRows(context, 16384, 96)),
  build(builder, field, current) {
    const outputColumns = field.columns * OUTPUT_SCALE;
    const outputRows = field.rows * OUTPUT_SCALE;
    const velocities = builder.upload('velocities', 'float32x2', field.velocities);
    const parameterBuffer = builder.allocate(
      'parameters',
      'float32',
      GPU_LINE_INTEGRAL_CONVOLUTION_PARAMETER_LENGTH
    );
    const wordBuffer = builder.allocate(
      'words',
      'uint32',
      GPU_LINE_INTEGRAL_CONVOLUTION_UINT32_PARAMETER_LENGTH
    );
    const north = field.rows * field.cellSize;
    const grid = makeGPURasterMetadata({
      width: outputColumns,
      height: outputRows,
      origin: [0, north],
      cellSize: field.cellSize / OUTPUT_SCALE,
      rowDirection: 'south'
    });
    const values = builder.allocate('values', 'float32', outputColumns * outputRows);
    const speeds = builder.allocate('speeds', 'float32', outputColumns * outputRows);
    builder.graph.add(
      new GPULineIntegralConvolution({
        velocities: velocities.view,
        fieldWidth: field.columns,
        fieldHeight: field.rows,
        grid,
        stepCount: Math.round(current.stepCount),
        parameters: parameterBuffer.view,
        uint32Parameters: wordBuffer.view,
        output: {values: values.view, speeds: speeds.view}
      })
    );
    return {
      outputs: {values, speeds},
      update: next => {
        const settings = {
          fieldPlacement: {
            origin: [0, north],
            cellSize: [field.cellSize, -field.cellSize]
          } as const,
          stepLength: next.stepLength,
          seed: Math.round(next.seed)
        };
        parameterBuffer.write(getGPULineIntegralConvolutionParameterValues(settings, grid));
        wordBuffer.write(getGPULineIntegralConvolutionUint32ParameterValues(settings));
      }
    };
  },
  rebuildOn: ['stepCount'],
  // x draws the curtain between the field's speed (left) and the streaks convolved along its
  // direction (right); y is the length of each convolution step.
  interaction: {
    kind: 'swipe',
    hint: 'swipe speed | streaks',
    rest: [0.16, 1 - getFractionOf(findParameter(parameters, 'stepLength'), 0.5)],
    resolve(pointer, {values}) {
      const stepLength = getParameterAt(findParameter(parameters, 'stepLength'), 1 - pointer.unitY);
      return {
        values: {stepLength},
        curtain: pointer.x,
        glyphs: [{shape: 'curtain', x: pointer.x}],
        readout: `speed | streaks · stepLength ${formatNumber(stepLength)} · ${values.stepCount} steps`
      };
    }
  },
  draw: ({inputs, outputs, interaction}) => [
    {
      layer: 'raster',
      values: outputs.speeds,
      columns: inputs.columns * OUTPUT_SCALE,
      rows: inputs.rows * OUTPUT_SCALE,
      smoothing: true
    },
    {
      layer: 'raster',
      clip: {side: 'right', x: interaction.curtain ?? 0},
      values: outputs.values,
      columns: inputs.columns * OUTPUT_SCALE,
      rows: inputs.rows * OUTPUT_SCALE,
      ramp: 'sequential',
      range: [0.2, 0.8],
      alpha: 0.75
    }
  ]
});
