// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUTerrainSurfaceRunoffFaceCount,
  getGPUTerrainSurfaceRunoffParameterValues,
  GPU_TERRAIN_SURFACE_RUNOFF_PARAMETER_LENGTH,
  GPUTerrainShallowWaterRunoff
} from '@luma-contributors/analysis/gpu-terrain';
import {
  makeGPURasterBand,
  makeGPURasterMetadata
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {bindAxes} from '../../interaction';
import {parameters} from './terrain-shallow-water-runoff.parameters';

const COLUMNS = 54;
const ROWS = 8;
const CELL_COUNT = COLUMNS * ROWS;
const DAM_COLUMN = 21;
const COLOR_RANGE: [number, number] = [0, 1];

export default defineOperationRun({
  parameters,
  caption: 'A one-meter reservoir drains onto a dry bed. Color shows water depth after 24 steps.',
  // Adapt the flat-bed Ritter fixture to a narrow raster strip.
  createInputs: () =>
    Float32Array.from({length: CELL_COUNT}, (_, cell) => Number(cell % COLUMNS < DAM_COLUMN)),
  build(builder, initialDepth) {
    const grid = makeGPURasterMetadata({width: COLUMNS, height: ROWS, cellSize: [1, 8]});
    const elevation = builder.allocate('bed', 'float32', CELL_COUNT);
    const settings = builder.allocate(
      'parameters',
      'float32',
      GPU_TERRAIN_SURFACE_RUNOFF_PARAMETER_LENGTH
    );
    const depth = builder.allocate('depth', 'float32', CELL_COUNT);
    const depthRemainder = builder.allocate('depth-remainder', 'float32', CELL_COUNT);
    const momentum = builder.allocate('momentum', 'float32x2', CELL_COUNT);
    const maximumDepth = builder.allocate('maximum-depth', 'float32', CELL_COUNT);
    const faceCount = getGPUTerrainSurfaceRunoffFaceCount(COLUMNS, ROWS);
    const faceDischarge = builder.allocate('face-discharge', 'float32', faceCount);
    const zeroDepth = new Float32Array(CELL_COUNT);
    const zeroMomentum = new Float32Array(2 * CELL_COUNT);
    const zeroDischarge = new Float32Array(faceCount);
    const scalar = (name: string) => builder.allocate(name, 'float32', 1).view;
    const flag = (name: string) => builder.allocate(name, 'uint32', 1).view;
    builder.graph.add(
      new GPUTerrainShallowWaterRunoff({
        grid,
        elevation: makeGPURasterBand(elevation.view, grid, {id: 'bed'}),
        parameters: settings.view,
        stepCount: 24,
        state: {
          depth: depth.view,
          depthRemainder: depthRemainder.view,
          momentum: momentum.view,
          maximumDepth: maximumDepth.view,
          faceDischarge: faceDischarge.view
        },
        output: {
          velocityMagnitude: builder.allocate('speed', 'float32', CELL_COUNT).view,
          validity: builder.allocate('cell-validity', 'uint32', CELL_COUNT).view,
          status: {
            complete: flag('complete'),
            approximation: flag('approximation'),
            converged: flag('converged'),
            iterationCount: flag('iteration-count'),
            iterationLimitReached: flag('iteration-limit-reached'),
            validity: flag('status-validity'),
            cflExceeded: flag('cfl-exceeded'),
            rejectionCount: flag('rejection-count'),
            retryLimitReached: flag('retry-limit-reached'),
            minimumDurationReached: flag('minimum-duration-reached'),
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
      update: ({timeStep, manningRoughness}) => {
        settings.write(
          getGPUTerrainSurfaceRunoffParameterValues({timeStep, manningRoughness}, grid)
        );
        depth.write(initialDepth);
        depthRemainder.write(zeroDepth);
        momentum.write(zeroMomentum);
        maximumDepth.write(initialDepth);
        faceDischarge.write(zeroDischarge);
      }
    };
  },
  interaction: bindAxes(parameters, {
    kind: 'pad',
    hint: 'adjust time and drag',
    x: 'timeStep',
    y: 'manningRoughness',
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
      range: COLOR_RANGE
    },
    {
      layer: 'raster',
      values: outputs.depth,
      columns: COLUMNS,
      rows: ROWS,
      range: COLOR_RANGE,
      fade: true,
      smoothing: true
    }
  ]
});
