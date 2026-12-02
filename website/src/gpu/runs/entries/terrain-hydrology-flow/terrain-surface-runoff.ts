// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUTerrainSurfaceRunoffFaceCount,
  getGPUTerrainSurfaceRunoffParameterValues,
  GPU_TERRAIN_SURFACE_RUNOFF_PARAMETER_LENGTH,
  GPUTerrainSurfaceRunoff
} from '@luma-contributors/analysis/gpu-terrain';
import {
  makeGPURasterBand,
  makeGPURasterMetadata
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {bindAxes} from '../../interaction';
import {parameters} from './terrain-surface-runoff.parameters';

const COLUMNS = 42;
const ROWS = 26;
const CELL_COUNT = COLUMNS * ROWS;

export default defineOperationRun({
  parameters,
  caption: 'Change rain and step duration to see how water depth changes across the channel.',
  createInputs: () => {
    const elevation = new Float32Array(CELL_COUNT);
    const initialDepth = new Float32Array(CELL_COUNT);
    for (let cell = 0; cell < CELL_COUNT; cell++) {
      const column = (cell % COLUMNS) / (COLUMNS - 1);
      const row = Math.floor(cell / COLUMNS) / (ROWS - 1);
      const channel = row - 0.5 - 0.17 * Math.sin(2 * Math.PI * column);
      elevation[cell] = 0.065 * (1 - column) + 0.37 * channel ** 2;
      // Adapt the headless wet/dry front to a shallow upstream pool on a sloped bed.
      initialDepth[cell] =
        0.014 * Math.max(0, 1 - ((column - 0.12) / 0.18) ** 2 - (channel / 0.18) ** 2);
    }
    return {elevation, initialDepth};
  },
  build(builder, inputs) {
    const grid = makeGPURasterMetadata({width: COLUMNS, height: ROWS, cellSize: 2});
    const elevation = builder.upload('elevation', 'float32', inputs.elevation);
    const settings = builder.allocate(
      'parameters',
      'float32',
      GPU_TERRAIN_SURFACE_RUNOFF_PARAMETER_LENGTH
    );
    const depth = builder.allocate('depth', 'float32', CELL_COUNT);
    const depthRemainder = builder.allocate('depth-remainder', 'float32', CELL_COUNT);
    const faceCount = getGPUTerrainSurfaceRunoffFaceCount(COLUMNS, ROWS);
    const faceDischarge = builder.allocate('face-discharge', 'float32', faceCount);
    const maximumDepth = builder.allocate('maximum-depth', 'float32', CELL_COUNT);
    const zeroDepth = new Float32Array(CELL_COUNT);
    const zeroDischarge = new Float32Array(faceCount);
    const scalar = (id: string) => builder.allocate(id, 'float32', 1).view;
    const flag = (id: string) => builder.allocate(id, 'uint32', 1).view;
    builder.graph.add(
      new GPUTerrainSurfaceRunoff({
        grid,
        elevation: makeGPURasterBand(elevation.view, grid, {id: 'elevation'}),
        parameters: settings.view,
        boundary: 'open',
        stepCount: 20,
        state: {
          depth: depth.view,
          depthRemainder: depthRemainder.view,
          faceDischarge: faceDischarge.view,
          maximumDepth: maximumDepth.view
        },
        output: {
          velocityMagnitude: builder.allocate('speed', 'float32', CELL_COUNT).view,
          validity: builder.allocate('cell-validity', 'uint32', CELL_COUNT).view,
          status: {
            complete: flag('complete'),
            approximation: flag('approximation'),
            iterationCount: flag('iteration-count'),
            validity: flag('status-validity'),
            cflExceeded: flag('cfl-exceeded'),
            simulatedTime: scalar('simulated-time'),
            lastTimeStep: scalar('last-time-step'),
            massBalance: {
              initialStorage: scalar('initial-storage'),
              rainIn: scalar('rain-in'),
              infiltrationLoss: scalar('infiltration-loss'),
              outflow: scalar('outflow'),
              stored: scalar('stored'),
              residual: scalar('residual')
            }
          }
        }
      })
    );
    return {
      outputs: {elevation, depth},
      update: ({timeStep, rainfallRate}) => {
        settings.write(getGPUTerrainSurfaceRunoffParameterValues({timeStep, rainfallRate}, grid));
        depth.write(inputs.initialDepth);
        depthRemainder.write(zeroDepth);
        faceDischarge.write(zeroDischarge);
        maximumDepth.write(inputs.initialDepth);
      }
    };
  },
  interaction: bindAxes(parameters, {
    kind: 'pad',
    hint: 'adjust rain and time',
    x: 'timeStep',
    y: 'rainfallRate',
    decorate: (_values, pointer) => ({glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}]})
  }),
  draw: ({outputs}) => [
    {
      layer: 'raster',
      context: true,
      values: outputs.elevation,
      columns: COLUMNS,
      rows: ROWS,
      ramp: 'grey',
      range: [0, 0.18],
      smoothing: true
    },
    {
      layer: 'raster',
      values: outputs.depth,
      columns: COLUMNS,
      rows: ROWS,
      range: [0, 0.012],
      fade: true,
      smoothing: true
    }
  ]
});
