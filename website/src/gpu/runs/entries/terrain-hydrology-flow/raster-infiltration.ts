// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPURasterInfiltrationParameterValues,
  GPU_RASTER_INFILTRATION_PARAMETER_LENGTH,
  GPURasterInfiltration
} from '@luma-contributors/analysis/gpu-terrain';
import {
  makeGPURasterBand,
  makeGPURasterMetadata
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {bindAxes} from '../../interaction';
import {parameters} from './raster-infiltration.parameters';

const COLUMNS = 64;
const ROWS = 36;
const CELL_COUNT = COLUMNS * ROWS;

export default defineOperationRun({
  parameters,
  caption: 'Color shows rainfall excess. Grey shows soil conductivity where rain soaks in.',
  createInputs() {
    const rain = new Uint32Array(CELL_COUNT);
    const conductivity = new Float32Array(CELL_COUNT);
    // Adapt the GPU fixture's contrasting conductivities and calibrated rain to a storm map.
    for (let cell = 0; cell < CELL_COUNT; cell++) {
      const column = ((cell % COLUMNS) + 0.5) / COLUMNS;
      const row = (Math.floor(cell / COLUMNS) + 0.5) / ROWS;
      const soilBoundary = row - (0.52 + 0.18 * Math.sin(2 * Math.PI * column));
      conductivity[cell] = (1.7 + 4.6 / (1 + Math.exp(-soilBoundary / 0.026))) * 1e-6;
      const storm = ((column - 0.56) / 0.34) ** 2 + ((row - 0.39) / 0.36) ** 2;
      rain[cell] = Math.round(26 + 38 * Math.exp(-storm));
    }
    return {rain, conductivity};
  },
  build(builder, inputs) {
    const grid = makeGPURasterMetadata({width: COLUMNS, height: ROWS, cellSize: 30});
    const rain = builder.upload('rainfall', 'uint32', inputs.rain);
    const conductivity = builder.upload('conductivity', 'float32', inputs.conductivity);
    const state = builder.allocate('event-depths', 'float32x4', CELL_COUNT);
    const dryEvent = new Float32Array(4 * CELL_COUNT);
    const settings = builder.allocate(
      'settings',
      'float32',
      GPU_RASTER_INFILTRATION_PARAMETER_LENGTH
    );
    const excess = builder.allocate('rainfall-excess-rate', 'float32', CELL_COUNT);
    const flag = (id: string) => builder.allocate(id, 'uint32', 1).view;
    builder.graph.add(
      new GPURasterInfiltration({
        grid,
        rainfall: makeGPURasterBand(rain.view, grid, {id: 'rainfall', scale: 1e-3 / 3600}),
        model: {
          method: 'green-ampt',
          hydraulicConductivity: makeGPURasterBand(conductivity.view, grid, {id: 'conductivity'})
        },
        parameters: settings.view,
        state: {eventDepths: state.view},
        output: {
          infiltrationRate: builder.allocate('infiltration-rate', 'float32', CELL_COUNT).view,
          cumulativeInfiltration: builder.allocate('cumulative-infiltration', 'float32', CELL_COUNT)
            .view,
          rainfallExcessRate: excess.view,
          validity: builder.allocate('validity', 'uint32', CELL_COUNT).view,
          status: {
            iterationCount: flag('iteration-count'),
            converged: flag('converged'),
            iterationLimitReached: flag('iteration-limit-reached')
          }
        }
      })
    );
    return {
      outputs: {conductivity, excess},
      update({timeStep, wettingFrontSuctionHead}) {
        state.write(dryEvent);
        settings.write(
          getGPURasterInfiltrationParameterValues({
            timeStep,
            wettingFrontSuctionHead,
            moistureDeficit: 0.25
          })
        );
      }
    };
  },
  interaction: bindAxes(parameters, {
    kind: 'pad',
    hint: 'duration and suction',
    x: 'timeStep',
    y: 'wettingFrontSuctionHead',
    decorate: (values, pointer) => ({
      glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}],
      readout: `${values.timeStep} s · suction ${values.wettingFrontSuctionHead.toFixed(2)} m`
    })
  }),
  draw: ({outputs}) => [
    {
      layer: 'raster',
      context: true,
      values: outputs.conductivity,
      columns: COLUMNS,
      rows: ROWS,
      ramp: 'grey',
      range: [1e-6, 7e-6],
      smoothing: true
    },
    {
      layer: 'raster',
      values: outputs.excess,
      columns: COLUMNS,
      rows: ROWS,
      range: [0, 1.15e-5],
      fade: true,
      smoothing: true
    }
  ]
});
