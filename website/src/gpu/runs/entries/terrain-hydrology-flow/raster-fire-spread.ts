// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPURasterFireSpreadParameterValues,
  GPU_RASTER_FIRE_SPREAD_PARAMETER_LENGTH,
  GPURasterFireSpread,
  makeGPURasterBand,
  makeGPURasterMetadata
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {chooseSticky, createPointIndex, getRasterCellCenter} from '../../pick';
import {parameters} from './raster-fire-spread.parameters';

const COLUMNS = 41;
const ROWS = 27;
const IGNITION_COLUMN = 9;
const IGNITION_ROW = 9;

export default defineOperationRun({
  parameters,
  caption: 'Move the ignition to see arrival times in seconds across a synthetic firebreak.',
  createInputs({world}) {
    const cellCount = COLUMNS * ROWS;
    const ignition = new Uint32Array(cellCount);
    const barriers = new Uint32Array(cellCount);
    const rates = new Float32Array(cellCount);
    const centers = new Float32Array(cellCount * 2);
    const bounds = [0, 0, world.width, world.height] as const;
    // Scale up the GPU fixture's heterogeneous rates and wall with a single gap.
    for (let cell = 0; cell < cellCount; cell++) {
      const column = cell % COLUMNS;
      const row = Math.floor(cell / COLUMNS);
      rates[cell] = 0.7 + column / COLUMNS + 0.15 * Math.cos(row / 4 + column / 8);
      barriers[cell] = Number(column === 23 && (row < 14 || row > 16));
      const center = barriers[cell]
        ? [NaN, NaN]
        : getRasterCellCenter(COLUMNS, ROWS, bounds, column, row);
      centers.set(center, cell * 2);
    }
    return {
      ignition,
      barriers,
      rates,
      centers,
      cellIndex: createPointIndex(centers),
      source: IGNITION_ROW * COLUMNS + IGNITION_COLUMN
    };
  },
  build(builder, inputs) {
    const grid = makeGPURasterMetadata({width: COLUMNS, height: ROWS, cellSize: 10});
    const cellCount = inputs.rates.length;
    const headRate = builder.upload('head-rate', 'float32', inputs.rates);
    const barrierMask = builder.upload('barriers', 'uint32', inputs.barriers);
    const ignitionMask = builder.allocate('ignition', 'uint32', cellCount);
    const settings = builder.allocate(
      'parameters',
      'float32',
      GPU_RASTER_FIRE_SPREAD_PARAMETER_LENGTH
    );
    const arrivalTime = builder.allocate('arrival-time', 'float32', cellCount);
    builder.graph.add(
      new GPURasterFireSpread({
        grid,
        headRate: makeGPURasterBand(headRate.view, grid),
        ignitionMask: ignitionMask.view,
        barrierMask: barrierMask.view,
        parameters: settings.view,
        maximumIterations: 64,
        output: {
          arrivalTime: arrivalTime.view,
          spreadDirection: builder.allocate('spread-direction', 'float32x2', cellCount).view,
          status: {
            iterationCount: builder.allocate('iteration-count', 'uint32', 1).view,
            converged: builder.allocate('converged', 'uint32', 1).view,
            iterationLimitReached: builder.allocate('iteration-limit-reached', 'uint32', 1).view
          }
        }
      })
    );
    const packedSettings = new Float32Array(GPU_RASTER_FIRE_SPREAD_PARAMETER_LENGTH);
    return {
      outputs: {headRate, arrivalTime},
      update({lengthToBreadth, headDirectionRadians}) {
        inputs.ignition.fill(0);
        inputs.ignition[inputs.source] = 1;
        ignitionMask.write(inputs.ignition);
        settings.write(
          getGPURasterFireSpreadParameterValues(
            {lengthToBreadth, headDirectionRadians},
            grid,
            packedSettings
          )
        );
      }
    };
  },
  interaction: {
    kind: 'place',
    hint: 'move the ignition',
    rest: [(IGNITION_COLUMN + 0.5) / COLUMNS, (IGNITION_ROW + 0.5) / ROWS],
    resolve(pointer, {inputs}) {
      const source = chooseSticky(inputs.cellIndex, pointer.x, pointer.y, inputs.source);
      const rerun = source !== inputs.source;
      inputs.source = source;
      return {
        rerun,
        glyphs: [
          {shape: 'crosshair', at: [inputs.centers[source * 2], inputs.centers[source * 2 + 1]]}
        ],
        readout: `ignition [${source % COLUMNS}, ${Math.floor(source / COLUMNS)}]`
      };
    }
  },
  draw: ({outputs}) => [
    {
      layer: 'raster',
      context: true,
      values: outputs.headRate,
      columns: COLUMNS,
      rows: ROWS,
      range: [0.5, 1.8]
    },
    {
      layer: 'raster',
      values: outputs.arrivalTime,
      columns: COLUMNS,
      rows: ROWS,
      range: [0, 900],
      bands: 18
    }
  ]
});
