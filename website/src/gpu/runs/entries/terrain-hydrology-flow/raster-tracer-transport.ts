// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPURasterTracerTransportParameterValues,
  GPU_RASTER_TRACER_TRANSPORT_PARAMETER_LENGTH,
  GPURasterTracerTransport
} from '@luma-contributors/analysis/gpu-terrain';
import {
  makeGPURasterBand,
  makeGPURasterMetadata
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {bindAxes} from '../../interaction';
import {parameters} from './raster-tracer-transport.parameters';

const COLUMNS = 48;
const ROWS = 27;
const CELL_COUNT = COLUMNS * ROWS;
const RANGE: [number, number] = [0, 1];

export default defineOperationRun({
  parameters,
  caption: 'Grey marks the initial pulse. Color shows the transported concentration.',
  createInputs() {
    // Adapt the Gaussian advection–diffusion fixture to a 2D pulse in 1 m-deep water.
    const mass = Float32Array.from({length: CELL_COUNT}, (_, cell) => {
      const east = (cell % COLUMNS) + 0.5 - 11;
      const south = Math.floor(cell / COLUMNS) + 0.5 - ROWS / 2;
      return Math.exp(-0.5 * ((east / 2.6) ** 2 + (south / 2.2) ** 2));
    });
    return {
      mass,
      depth: new Float32Array(CELL_COUNT).fill(1),
      faceDischargeX: new Float32Array((COLUMNS + 1) * ROWS).fill(1),
      faceDischargeY: new Float32Array(COLUMNS * (ROWS + 1))
    };
  },
  build(builder, inputs) {
    const grid = makeGPURasterMetadata({width: COLUMNS, height: ROWS, cellSize: 1});
    const mass = builder.upload('initial-mass', 'float32', inputs.mass);
    const depth = builder.upload('water-depth', 'float32', inputs.depth);
    const concentration = builder.allocate('concentration', 'float32', CELL_COUNT);
    const settings = builder.allocate(
      'tracer-settings',
      'float32',
      GPU_RASTER_TRACER_TRANSPORT_PARAMETER_LENGTH
    );
    const statusWord = (name: string) => builder.allocate(name, 'uint32', 1).view;
    const ledgerWord = (name: string) => builder.allocate(name, 'float32', 1).view;
    builder.graph.add(
      new GPURasterTracerTransport({
        grid,
        depth: makeGPURasterBand(depth.view, grid),
        mass: mass.view,
        faceDischargeX: builder.upload('column-discharge', 'float32', inputs.faceDischargeX).view,
        faceDischargeY: builder.upload('row-discharge', 'float32', inputs.faceDischargeY).view,
        parameters: settings.view,
        scheme: 'muscl',
        boundary: 'open',
        // MUSCL weights the outgoing advection by 1.5. The slider maximum needs 65 substeps.
        maximumIterations: 68,
        output: {
          mass: builder.allocate('transported-mass', 'float32', CELL_COUNT).view,
          concentration: concentration.view,
          validity: builder.allocate('concentration-validity', 'uint32', CELL_COUNT).view,
          status: {
            validity: statusWord('validity'),
            approximation: statusWord('approximation'),
            complete: statusWord('complete'),
            iterationCount: statusWord('iteration-count'),
            converged: statusWord('converged'),
            iterationLimitReached: statusWord('iteration-limit-reached'),
            boundViolationCount: statusWord('bound-violation-count'),
            simulatedTime: ledgerWord('simulated-time'),
            massBalance: {
              initialMass: ledgerWord('ledger-initial-mass'),
              totalMass: ledgerWord('ledger-total-mass'),
              inflow: ledgerWord('ledger-inflow'),
              outflow: ledgerWord('ledger-outflow'),
              reactionLoss: ledgerWord('ledger-reaction-loss'),
              residual: ledgerWord('ledger-residual')
            }
          }
        }
      })
    );
    return {
      outputs: {mass, concentration},
      update({timeStep, diffusivity}) {
        settings.write(
          getGPURasterTracerTransportParameterValues(
            {timeStep, diffusivity, inflowConcentration: 0},
            grid
          )
        );
      }
    };
  },
  interaction: bindAxes(parameters, {
    kind: 'pad',
    hint: 'time and spread',
    x: 'timeStep',
    y: 'diffusivity',
    decorate: ({timeStep, diffusivity}, pointer) => ({
      glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}],
      readout: `${timeStep.toFixed(2)} s · ${diffusivity.toFixed(2)} m²/s`
    })
  }),
  draw: ({outputs}) => [
    {
      layer: 'raster',
      context: true,
      values: outputs.mass,
      columns: COLUMNS,
      rows: ROWS,
      range: RANGE,
      ramp: 'grey',
      fade: true,
      smoothing: true
    },
    {
      layer: 'raster',
      values: outputs.concentration,
      columns: COLUMNS,
      rows: ROWS,
      range: RANGE,
      fade: true,
      smoothing: true
    }
  ]
});
