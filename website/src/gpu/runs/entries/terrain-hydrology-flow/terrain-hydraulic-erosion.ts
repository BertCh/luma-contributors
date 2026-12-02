// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUTerrainHydraulicErosionParameterValues,
  GPU_TERRAIN_HYDRAULIC_EROSION_PARAMETER_LENGTH,
  GPUTerrainHydraulicErosion
} from '@luma-contributors/analysis/gpu-terrain';
import {
  getGPURasterArithmeticParameterValues,
  GPURasterArithmetic,
  makeGPURasterBand,
  makeGPURasterMetadata
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {bindAxes} from '../../interaction';
import {parameters} from './terrain-hydraulic-erosion.parameters';

const COLUMNS = 48;
const ROWS = 28;
const CELL_COUNT = COLUMNS * ROWS;
const dimensions = {columns: COLUMNS, rows: ROWS};

export default defineOperationRun({
  parameters,
  caption: 'Bed elevation change after 16 time steps. Blue is erosion and red is deposition.',
  createInputs: () => {
    const elevation = new Float32Array(CELL_COUNT);
    const initialDepth = new Float32Array(CELL_COUNT);
    for (let cell = 0; cell < CELL_COUNT; cell++) {
      const column = (cell % COLUMNS) / (COLUMNS - 1);
      const row = Math.floor(cell / COLUMNS) / (ROWS - 1);
      const channel = row - 0.5 - 0.16 * Math.sin(2 * Math.PI * column);
      const knoll = Math.exp(-((column - 0.36) ** 2 / 0.018 + (row - 0.22) ** 2 / 0.035));
      // Expand the headless downhill exchange fixture into a valley with an upstream wet patch.
      elevation[cell] = 0.2 + 1.5 * (1 - column) + 4 * channel ** 2 + 1.4 * knoll;
      initialDepth[cell] = 0.18 * Math.exp(-((column - 0.24) ** 2 / 0.04 + channel ** 2 / 0.012));
    }
    return {elevation, initialDepth};
  },
  build(builder, inputs) {
    const grid = makeGPURasterMetadata({width: COLUMNS, height: ROWS, cellSize: 0.5});
    const original = builder.upload('original-bed', 'float32', inputs.elevation);
    const elevation = builder.upload('elevation', 'float32', inputs.elevation);
    const settings = builder.allocate(
      'parameters',
      'float32',
      GPU_TERRAIN_HYDRAULIC_EROSION_PARAMETER_LENGTH
    );
    const waterDepth = builder.allocate('water-depth', 'float32', CELL_COUNT);
    const sediment = builder.allocate('sediment', 'float32', CELL_COUNT);
    const outflowFlux = builder.allocate('outflow-flux', 'float32', 4 * CELL_COUNT);
    const velocity = builder.allocate('velocity', 'float32', 2 * CELL_COUNT);
    const zeroSediment = new Float32Array(CELL_COUNT);
    const zeroFlux = new Float32Array(4 * CELL_COUNT);
    const zeroVelocity = new Float32Array(2 * CELL_COUNT);
    const scalar = (id: string) => builder.allocate(id, 'float32', 1).view;
    const flag = (id: string) => builder.allocate(id, 'uint32', 1).view;
    builder.graph.add(
      new GPUTerrainHydraulicErosion({
        grid,
        boundary: 'open',
        stepCount: 16,
        parameters: settings.view,
        output: {
          elevation: makeGPURasterBand(elevation.view, grid, {id: 'elevation'}),
          waterDepth: waterDepth.view,
          sediment: sediment.view,
          outflowFlux: outflowFlux.view,
          velocity: velocity.view,
          status: {
            complete: flag('complete'),
            approximation: flag('approximation'),
            iterationCount: flag('iteration-count'),
            validity: flag('validity'),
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
    const difference = builder.upload(
      'difference-parameters',
      'float32',
      getGPURasterArithmeticParameterValues({operation: 'subtract'})
    );
    builder.graph.add(
      new GPURasterArithmetic({
        cellCount: CELL_COUNT,
        a: elevation.view,
        b: original.view,
        parameters: difference.view,
        output: {values: change.view}
      })
    );
    return {
      outputs: {original, change},
      update: ({rainfallRate, dissolutionRate}) => {
        elevation.write(inputs.elevation);
        waterDepth.write(inputs.initialDepth);
        sediment.write(zeroSediment);
        outflowFlux.write(zeroFlux);
        velocity.write(zeroVelocity);
        settings.write(
          getGPUTerrainHydraulicErosionParameterValues(
            {
              rainfallRate,
              dissolutionRate,
              timeStep: 0.1,
              pipeArea: 0.25,
              sedimentCapacity: 0.35,
              depositionRate: 0.9,
              evaporationRate: 0.17
            },
            grid
          )
        );
      }
    };
  },
  interaction: bindAxes(parameters, {
    kind: 'pad',
    hint: 'rain and dissolution',
    x: 'rainfallRate',
    y: 'dissolutionRate',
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
      elevation: 12,
      range: [0.2, 4.5],
      smoothing: true
    },
    {
      layer: 'raster',
      ...dimensions,
      values: outputs.change,
      ramp: 'diverging',
      range: [-0.12, 0.12],
      alpha: 0.8,
      smoothing: true
    }
  ]
});
