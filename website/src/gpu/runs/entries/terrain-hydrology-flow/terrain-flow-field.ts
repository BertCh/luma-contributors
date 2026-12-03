// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// GPUTerrainFlowField deflects a uniform wind over the DEM, writing a (u, v) per cell. The vectors
// are shown through GPULineIntegralConvolution, which smears noise along them, over the relief.

import {
  getGPUTerrainFlowFieldParameterValues,
  GPUTerrainFlowField
} from '@luma-contributors/analysis/gpu-terrain';
import {
  getGPULineIntegralConvolutionParameterValues,
  getGPULineIntegralConvolutionUint32ParameterValues,
  GPULineIntegralConvolution,
  GPU_LINE_INTEGRAL_CONVOLUTION_PARAMETER_LENGTH,
  GPU_LINE_INTEGRAL_CONVOLUTION_UINT32_PARAMETER_LENGTH,
  makeGPURasterBand,
  makeGPURasterMetadata
} from '@luma-contributors/analysis/raster-analysis';
import {uploadTerrainContext} from '../terrain-relief-light/support/terrain';
import {defineOperationRun} from '../../define-run';
import {aimAround} from '../../interaction';
import {parameters} from './terrain-flow-field.parameters';
import {createTerrainInputsWithDetail} from './shared/terrain';

const OUTPUT_SCALE = 2;

export default defineOperationRun({
  parameters,
  caption: 'Wind bends around ridges and speeds over summits; noise is streaked along the vectors.',
  createInputs: async context => {
    const terrain = await createTerrainInputsWithDetail(context);
    // The terrain producer and LIC share raster-local axes: east and increasing image rows.
    const grid = makeGPURasterMetadata({
      width: terrain.columns,
      height: terrain.rows,
      cellSize: terrain.cellSize,
      rowDirection: 'north'
    });
    return {...terrain, grid};
  },
  build(builder, terrain) {
    const {columns, rows, cellCount, cellSize, grid} = terrain;
    const elevation = builder.upload('dem', 'float32', terrain.elevation);
    const flowFieldParameters = builder.allocate('flow-field-parameters', 'float32', 8);
    const velocities = builder.allocate('velocities', 'float32x2', cellCount);
    builder.graph.add(
      new GPUTerrainFlowField({
        grid,
        elevation: makeGPURasterBand(elevation.view, grid, {id: 'dem'}),
        parameters: flowFieldParameters.view,
        output: {velocities: velocities.view}
      })
    );
    const outputCount = cellCount * OUTPUT_SCALE * OUTPUT_SCALE;
    const licParameters = builder.allocate(
      'lic-parameters',
      'float32',
      GPU_LINE_INTEGRAL_CONVOLUTION_PARAMETER_LENGTH
    );
    const licWords = builder.allocate(
      'lic-words',
      'uint32',
      GPU_LINE_INTEGRAL_CONVOLUTION_UINT32_PARAMETER_LENGTH
    );
    const outputGrid = makeGPURasterMetadata({
      width: columns * OUTPUT_SCALE,
      height: rows * OUTPUT_SCALE,
      cellSize: cellSize / OUTPUT_SCALE,
      rowDirection: 'north'
    });
    const values = builder.allocate('values', 'float32', outputCount);
    const speeds = builder.allocate('speeds', 'float32', outputCount);
    builder.graph.add(
      new GPULineIntegralConvolution({
        velocities: velocities.view,
        fieldWidth: columns,
        fieldHeight: rows,
        grid: outputGrid,
        stepCount: 20,
        parameters: licParameters.view,
        uint32Parameters: licWords.view,
        output: {values: values.view, speeds: speeds.view}
      })
    );
    return {
      outputs: {terrainContext: uploadTerrainContext(builder, terrain.detail), values, speeds},
      update: current => {
        const angle = (current['windDirection'] * Math.PI) / 180;
        flowFieldParameters.write(
          getGPUTerrainFlowFieldParameterValues(
            {
              // The control uses north-up angles. The terrain producer's row axis points south.
              wind: [Math.cos(angle), -Math.sin(angle)],
              verticalExaggeration: current['verticalExaggeration']
            },
            grid
          )
        );
        const settings = {
          fieldPlacement: {origin: [0, 0], cellSize: [cellSize, cellSize]} as const,
          stepLength: 0.5
        };
        licParameters.write(getGPULineIntegralConvolutionParameterValues(settings, outputGrid));
        licWords.write(getGPULineIntegralConvolutionUint32ParameterValues({seed: 0}));
      }
    };
  },
  // The pointer is the wind: its compass angle around the middle of the map is windDirection, and
  // the farther out it sits the more the relief is exaggerated.
  interaction: aimAround(parameters, {
    hint: 'aim the wind',
    angle: 'windDirection',
    convention: 'math',
    distance: {parameter: 'verticalExaggeration'},
    readout: values =>
      `wind ${values['windDirection']} deg · verticalExaggeration ${values['verticalExaggeration']}`
  }),
  draw: ({inputs, outputs}) => [
    outputs.terrainContext,
    {
      // Speed relative to the free-stream wind (1): blue slows, red speeds up.
      layer: 'raster',
      values: outputs.speeds,
      columns: inputs.columns * OUTPUT_SCALE,
      rows: inputs.rows * OUTPUT_SCALE,
      ramp: 'diverging',
      range: [0, 2],
      alpha: 0.55,
      smoothing: true
    },
    {
      layer: 'raster',
      values: outputs.values,
      columns: inputs.columns * OUTPUT_SCALE,
      rows: inputs.rows * OUTPUT_SCALE,
      ramp: 'sequential',
      range: [0.2, 0.8],
      alpha: 0.4
    }
  ]
});
