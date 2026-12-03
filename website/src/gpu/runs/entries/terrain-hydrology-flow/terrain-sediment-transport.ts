// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUTerrainSedimentTransportParameterValues,
  GPU_TERRAIN_SEDIMENT_TRANSPORT_PARAMETER_LENGTH,
  GPUTerrainSedimentTransport
} from '@luma-contributors/analysis/gpu-terrain';
import {
  getGPURasterArithmeticParameterValues,
  GPURasterArithmetic,
  makeGPURasterBand,
  makeGPURasterMetadata
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {bindAxes} from '../../interaction';
import {parameters} from './terrain-sediment-transport.parameters';

const COLUMNS = 56;
const ROWS = 32;
const CELL_COUNT = COLUMNS * ROWS;
const STEP_COUNT = 8;
const dimensions = {columns: COLUMNS, rows: ROWS};

export default defineOperationRun({
  parameters,
  caption: 'Bed change after 2 s of prescribed flow. Blue is erosion and red is deposition.',
  createInputs() {
    const elevation = new Float32Array(CELL_COUNT);
    const sediment = new Float32Array(CELL_COUNT);
    const depth = new Float32Array(CELL_COUNT);
    const velocity = new Float32Array(2 * CELL_COUNT);
    for (let cell = 0; cell < CELL_COUNT; cell++) {
      const column = (cell % COLUMNS) / (COLUMNS - 1);
      const row = Math.floor(cell / COLUMNS) / (ROWS - 1);
      const phase = 2 * Math.PI * (column - 0.1);
      const channel = row - (0.5 + 0.14 * Math.sin(phase));
      const wetness = Math.exp(-((channel / 0.13) ** 2));
      // Extend the headless downhill exchange fixture with an upstream sediment patch.
      const drop = 1.2 / (1 + Math.exp(28 * (column - 0.52)));
      elevation[cell] = 0.2 + 1.8 * (1 - column) + drop + 6 * channel ** 2;
      sediment[cell] = 0.35 * wetness * Math.exp(-(((column - 0.24) / 0.15) ** 2));
      depth[cell] = 0.45 * wetness;
      velocity[2 * cell] = 0.72 * wetness;
      velocity[2 * cell + 1] = 0.32 * Math.cos(phase) * wetness;
    }
    return {elevation, sediment, depth, velocity};
  },
  build(builder, inputs) {
    const grid = makeGPURasterMetadata({width: COLUMNS, height: ROWS, cellSize: 0.5});
    const original = builder.upload('initial-elevation', 'float32', inputs.elevation);
    const initialSediment = builder.upload('initial-sediment', 'float32', inputs.sediment);
    const depth = builder.upload('water-depth', 'float32', inputs.depth);
    const velocity = builder.upload('velocity', 'float32x2', inputs.velocity);
    const settings = builder.allocate(
      'parameters',
      'float32',
      GPU_TERRAIN_SEDIMENT_TRANSPORT_PARAMETER_LENGTH
    );
    const elevation = builder.allocate('elevation', 'float32', CELL_COUNT);
    const sediment = builder.allocate('sediment', 'float32', CELL_COUNT);
    const validity = builder.allocate('validity', 'uint32', CELL_COUNT);
    const flag = (id: string) => builder.allocate(id, 'uint32', 1).view;
    const scalar = (id: string) => builder.allocate(id, 'float32', 1).view;
    const forcing = {
      depth: makeGPURasterBand(depth.view, grid, {id: 'depth'}),
      velocity: velocity.view
    };
    builder.graph.add(
      new GPUTerrainSedimentTransport({
        grid,
        elevation: makeGPURasterBand(original.view, grid, {id: 'bed'}),
        sediment: initialSediment.view,
        flowSteps: Array.from({length: STEP_COUNT}, () => forcing),
        parameters: settings.view,
        output: {
          elevation: elevation.view,
          sediment: sediment.view,
          validity: validity.view,
          status: {
            complete: flag('complete'),
            approximation: flag('approximation'),
            validity: flag('status-validity'),
            stepCount: flag('step-count'),
            cflExceeded: flag('cfl-exceeded'),
            massBalanceExceeded: flag('mass-balance-exceeded'),
            massBalance: {
              initialMaterial: scalar('initial-material'),
              storedMaterial: scalar('stored-material'),
              outflow: scalar('outflow'),
              residual: scalar('residual')
            }
          }
        }
      })
    );
    const change = builder.allocate('bed-change', 'float32', CELL_COUNT);
    const subtract = builder.upload(
      'subtract-parameters',
      'float32',
      getGPURasterArithmeticParameterValues({operation: 'subtract'})
    );
    builder.graph.add(
      new GPURasterArithmetic({
        cellCount: CELL_COUNT,
        a: elevation.view,
        b: original.view,
        parameters: subtract.view,
        output: {values: change.view}
      })
    );
    return {
      outputs: {original, change},
      update: ({sedimentCapacity, depositionRate}) => {
        settings.write(
          getGPUTerrainSedimentTransportParameterValues(
            {timeStep: 0.25, sedimentCapacity, depositionRate, maximumBedChange: 0.1},
            grid
          )
        );
      }
    };
  },
  interaction: bindAxes(parameters, {
    kind: 'pad',
    hint: 'capacity and deposition',
    x: 'sedimentCapacity',
    y: 'depositionRate',
    decorate: (_values, pointer) => ({glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}]})
  }),
  draw: ({outputs}) => [
    {
      layer: 'raster',
      ...dimensions,
      values: outputs.original,
      context: true,
      ramp: 'grey',
      hillshade: 0.8,
      elevation: 10,
      range: [0.2, 5],
      smoothing: true
    },
    {
      layer: 'raster',
      ...dimensions,
      values: outputs.change,
      ramp: 'diverging',
      range: [-0.3, 0.3],
      alpha: 0.8,
      smoothing: true
    }
  ]
});
