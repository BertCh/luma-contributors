// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUTerrainStreamPowerErosionParameterValues,
  GPU_TERRAIN_STREAM_POWER_EROSION_PARAMETER_LENGTH,
  GPUTerrainStreamPowerErosion
} from '@luma-contributors/analysis/gpu-terrain';
import {
  getGPURasterArithmeticParameterValues,
  GPURasterArithmetic,
  makeGPURasterBand,
  makeGPURasterMetadata
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {bindAxes} from '../../interaction';
import {parameters} from './terrain-stream-power-erosion.parameters';

const COLUMNS = 48;
const ROWS = 27;
const CELL_COUNT = COLUMNS * ROWS;
const dimensions = {columns: COLUMNS, rows: ROWS};

export default defineOperationRun({
  parameters,
  caption: 'Elevation change in meters. Blue marks lowering and red marks deposition.',
  createInputs: () => {
    const grid = makeGPURasterMetadata({width: COLUMNS, height: ROWS});
    const elevation = new Float32Array(CELL_COUNT);
    const flowDirections = new Uint32Array(CELL_COUNT);
    const drainageArea = new Float32Array(CELL_COUNT).fill(1);
    const channelRow = (column: number) => (ROWS - 1) / 2 + 4 * Math.sin(column / 8);

    // Expand the branching D8 test fixture into a valley whose receivers are all one column east.
    // A single west-to-east pass sums the unit cell areas at these known receivers.
    for (let column = 0; column < COLUMNS; column++) {
      const remaining = COLUMNS - 1 - column;
      for (let row = 0; row < ROWS; row++) {
        const cell = row * COLUMNS + column;
        const distance = Math.abs(row - channelRow(column));
        const bank = 0.32 * distance ** 1.6 * (0.4 + (0.6 * remaining) / (COLUMNS - 1));
        elevation[cell] = 1 + 0.24 * remaining + bank;
        if (remaining === 0) continue;
        const rowOffset = Math.sign(Math.round(channelRow(column + 1)) - row);
        flowDirections[cell] = rowOffset < 0 ? 128 : rowOffset > 0 ? 2 : 1;
        drainageArea[cell + 1 + rowOffset * COLUMNS] += drainageArea[cell];
      }
    }
    return {grid, elevation, flowDirections, drainageArea};
  },
  build(builder, {grid, elevation, flowDirections, drainageArea}) {
    const original = builder.upload('source-elevation', 'float32', elevation);
    const settings = builder.allocate(
      'stream-power-parameters',
      'float32',
      GPU_TERRAIN_STREAM_POWER_EROSION_PARAMETER_LENGTH
    );
    const revised = builder.allocate('revised-elevation', 'float32', CELL_COUNT);
    const statusWord = (id: string) => builder.allocate(id, 'uint32', 1).view;
    builder.graph.add(
      new GPUTerrainStreamPowerErosion({
        grid,
        elevation: makeGPURasterBand(original.view, grid),
        flowDirections: builder.upload('flow-directions', 'uint32', flowDirections).view,
        drainageArea: builder.upload('drainage-area', 'float32', drainageArea).view,
        parameters: settings.view,
        maximumIterations: COLUMNS,
        output: {
          elevation: revised.view,
          validity: builder.allocate('validity', 'uint32', CELL_COUNT).view,
          status: {
            iterationCount: statusWord('iteration-count'),
            converged: statusWord('converged'),
            iterationLimitReached: statusWord('iteration-limit-reached'),
            validity: statusWord('status-validity'),
            massResidual: builder.allocate('mass-residual', 'float32', 1).view
          }
        }
      })
    );
    const change = builder.allocate('elevation-change', 'float32', CELL_COUNT);
    builder.graph.add(
      new GPURasterArithmetic({
        cellCount: CELL_COUNT,
        a: revised.view,
        b: original.view,
        parameters: builder.upload(
          'difference-parameters',
          'float32',
          getGPURasterArithmeticParameterValues({operation: 'subtract'})
        ).view,
        output: {values: change.view}
      })
    );
    return {
      outputs: {original, change},
      update: ({erodibility, thermalRelaxation}) =>
        settings.write(
          getGPUTerrainStreamPowerErosionParameterValues(
            {erodibility, thermalRelaxation, talusAngle: 20},
            grid
          )
        )
    };
  },
  interaction: bindAxes(parameters, {
    kind: 'pad',
    hint: 'incision and relaxation',
    x: 'erodibility',
    y: 'thermalRelaxation',
    decorate: (_values, pointer) => ({glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}]})
  }),
  draw: ({outputs}) => [
    {
      layer: 'raster',
      ...dimensions,
      values: outputs.original,
      context: true,
      ramp: 'grey',
      range: [1, 45],
      hillshade: 0.8,
      elevation: 12,
      smoothing: true
    },
    {
      layer: 'raster',
      ...dimensions,
      values: outputs.change,
      ramp: 'diverging',
      range: [-1.25, 1.25],
      alpha: 0.8,
      smoothing: true
    }
  ]
});
