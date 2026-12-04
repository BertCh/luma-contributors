// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUTerrainRunoffEnsembleParameterValues,
  getGPUTerrainSurfaceRunoffFaceCount,
  getGPUTerrainSurfaceRunoffParameterValues,
  GPU_TERRAIN_SURFACE_RUNOFF_PARAMETER_LENGTH,
  GPUTerrainRunoffEnsemble
} from '@luma-contributors/analysis/gpu-terrain';
import {
  makeGPURasterBand,
  makeGPURasterMetadata
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {bindAxes} from '../../interaction';
import {parameters} from './terrain-runoff-ensemble.parameters';

const COLUMNS = 36;
const ROWS = 24;
const CELL_COUNT = COLUMNS * ROWS;

export default defineOperationRun({
  parameters,
  caption:
    'Two accepted worlds vote in a synthetic basin. A third world exceeds the fixed-step CFL limit.',
  createInputs() {
    // Extend the accepted/rejected step fixture to a basin with a masked edge and varying depth.
    const terrain = new Float32Array(CELL_COUNT);
    const validity = new Uint32Array(CELL_COUNT);
    const depths = [
      new Float32Array(CELL_COUNT),
      new Float32Array(CELL_COUNT),
      new Float32Array(CELL_COUNT)
    ];
    for (let cell = 0; cell < CELL_COUNT; cell++) {
      const column = ((cell % COLUMNS) + 0.5) / COLUMNS;
      const row = (Math.floor(cell / COLUMNS) + 0.5) / ROWS;
      const channel = row - (0.5 + 0.15 * Math.sin(2 * Math.PI * column));
      terrain[cell] = 0.22 * column + 3 * channel ** 2;
      validity[cell] = Math.abs(channel) < 0.39 ? 1 : 0;
      depths[0][cell] = validity[cell] ? 0.15 + 0.37 * Math.exp(-28 * channel ** 2) : 0;
      depths[1][cell] = validity[cell] ? 0.12 + 0.39 * Math.exp(-24 * (channel + 0.13) ** 2) : 0;
      depths[2][cell] = validity[cell] ? 1 : 0;
    }
    return {terrain, validity, depths};
  },
  build(builder, inputs) {
    const grid = makeGPURasterMetadata({width: COLUMNS, height: ROWS, cellSize: [1, 8]});
    const terrain = builder.upload('elevation', 'float32', inputs.terrain);
    const validity = builder.upload('elevation-validity', 'uint32', inputs.validity);
    const threshold = builder.allocate('depth-threshold', 'float32', 1);
    const probabilities = builder.allocate('exceedance-probability', 'float32', CELL_COUNT);
    const faceCount = getGPUTerrainSurfaceRunoffFaceCount(COLUMNS, ROWS);
    const zeroDepthRemainder = new Float32Array(CELL_COUNT);
    const zeroDischarge = new Float32Array(faceCount);
    const worlds = inputs.depths.map((initialDepth, index) => {
      const floats = (field: string, length = 1) =>
        builder.allocate(`world-${index}-${field}`, 'float32', length);
      const words = (field: string, length = 1) =>
        builder.allocate(`world-${index}-${field}`, 'uint32', length).view;
      const parametersBuffer = floats('parameters', GPU_TERRAIN_SURFACE_RUNOFF_PARAMETER_LENGTH);
      const depth = floats('depth', CELL_COUNT);
      const depthRemainder = floats('depth-remainder', CELL_COUNT);
      const maximumDepth = floats('maximum-depth', CELL_COUNT);
      const faceDischarge = floats('face-discharge', faceCount);
      return {
        ports: {
          parameters: parametersBuffer.view,
          state: {
            depth: depth.view,
            depthRemainder: depthRemainder.view,
            maximumDepth: maximumDepth.view,
            faceDischarge: faceDischarge.view
          },
          output: {
            velocityMagnitude: floats('speed', CELL_COUNT).view,
            validity: words('cell-validity', CELL_COUNT),
            status: {
              complete: words('complete'),
              approximation: words('approximation'),
              iterationCount: words('iteration-count'),
              validity: words('valid-state'),
              cflExceeded: words('cfl-exceeded'),
              simulatedTime: floats('simulated-time').view,
              lastTimeStep: floats('last-time-step').view,
              massBalance: {
                initialStorage: floats('initial-storage').view,
                rainIn: floats('rain-in').view,
                infiltrationLoss: floats('infiltration-loss').view,
                outflow: floats('outflow').view,
                stored: floats('stored').view,
                residual: floats('residual').view
              }
            }
          }
        },
        reset(rainfallRate: number) {
          // Hold duration and initial conditions steady as the pointer explores the fold.
          parametersBuffer.write(
            getGPUTerrainSurfaceRunoffParameterValues(
              {
                timeStep: index === 2 ? 0.25 : 1 / 32,
                rainfallRate: rainfallRate * (index === 1 ? 0.5 : 1)
              },
              grid
            )
          );
          depth.write(initialDepth);
          depthRemainder.write(zeroDepthRemainder);
          maximumDepth.write(initialDepth);
          faceDischarge.write(zeroDischarge);
        }
      };
    });
    builder.graph.add(
      builder.own(
        new GPUTerrainRunoffEnsemble({
          grid,
          elevation: makeGPURasterBand(terrain.view, grid, {validity: validity.view}),
          timeStepping: 'fixed',
          stepCount: 1,
          worlds: worlds.map(world => world.ports),
          depthThreshold: threshold.view,
          output: {
            exceedanceProbability: probabilities.view,
            validCount: builder.allocate('accepted-count', 'uint32', CELL_COUNT).view,
            validity: builder.allocate('fold-validity', 'uint32', CELL_COUNT).view,
            status: {
              complete: builder.allocate('all-worlds-complete', 'uint32', 1).view,
              invalidCount: builder.allocate('incomplete-world-count', 'uint32', 1).view
            }
          }
        })
      )
    );
    return {
      outputs: {terrain, probabilities},
      update({depthThreshold, rainfallRate}) {
        threshold.write(getGPUTerrainRunoffEnsembleParameterValues(depthThreshold));
        for (const world of worlds) world.reset(rainfallRate);
      }
    };
  },
  interaction: bindAxes(parameters, {
    kind: 'pad',
    hint: 'vary threshold and rain',
    x: 'depthThreshold',
    y: 'rainfallRate',
    decorate({depthThreshold, rainfallRate}, pointer) {
      return {
        glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}],
        readout: `Depth > ${depthThreshold.toFixed(3)} m · rain ${rainfallRate.toFixed(2)} m/s`
      };
    }
  }),
  draw: ({outputs}) => [
    {
      layer: 'raster',
      context: true,
      values: outputs.terrain,
      columns: COLUMNS,
      rows: ROWS,
      ramp: 'grey',
      range: [0, 1]
    },
    {
      layer: 'raster',
      values: outputs.probabilities,
      columns: COLUMNS,
      rows: ROWS,
      range: [0, 1],
      alpha: 0.9
    }
  ]
});
