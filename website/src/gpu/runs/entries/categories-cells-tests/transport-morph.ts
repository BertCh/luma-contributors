// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUSinkhornDivergenceParameterValues,
  getGPUTransportMorphParameterValues,
  GPU_SINKHORN_DIVERGENCE_PARAMETER_LENGTH,
  GPU_TRANSPORT_MORPH_RASTER_PARAMETER_LENGTH,
  GPUSinkhornDivergence,
  GPUTransportMorph
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {
  makeGPURasterBand,
  makeGPURasterMetadata
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {bindAxes} from '../../interaction';
import {parameters} from './transport-morph.parameters';

const COLUMNS = 12;
const ROWS = 8;
const CELL_COUNT = COLUMNS * ROWS;
const GRID = makeGPURasterMetadata({width: COLUMNS, height: ROWS, origin: [0, ROWS]});
const scrubTime = bindAxes(parameters, {kind: 'time', hint: 'scrub transport time', x: 'time'});

export default defineOperationRun({
  parameters,
  caption:
    'Synthetic unit mass moves from the left pair of cells to the right. Higher epsilon sends more mass along the diagonals.',
  createInputs: ({world}) => {
    const source = new Float32Array(CELL_COUNT);
    const destination = new Float32Array(CELL_COUNT);
    const landmarks = [];
    for (const row of [1, 6]) {
      source[row * COLUMNS + 2] = 0.5;
      destination[row * COLUMNS + 9] = 0.5;
      for (const column of [2, 9]) {
        landmarks.push(((column + 0.5) / COLUMNS) * world.width, 1 - (row + 0.5) / ROWS);
      }
    }
    return {source, destination, landmarks: Float32Array.from(landmarks)};
  },
  build(builder, inputs) {
    const solverParameters = builder.allocate(
      'solver-parameters',
      'float32',
      GPU_SINKHORN_DIVERGENCE_PARAMETER_LENGTH
    );
    const morphParameters = builder.allocate(
      'morph-parameters',
      'float32',
      GPU_TRANSPORT_MORPH_RASTER_PARAMETER_LENGTH
    );
    const crossPlan = {
      sourceLogMass: builder.allocate('source-log-mass', 'float32', CELL_COUNT).view,
      targetLogMass: builder.allocate('target-log-mass', 'float32', CELL_COUNT).view,
      sourcePotential: builder.allocate('source-potential', 'float32', CELL_COUNT).view,
      targetPotential: builder.allocate('target-potential', 'float32', CELL_COUNT).view,
      epsilon: builder.allocate('live-epsilon', 'float32', 1).view
    };
    const converged = builder.allocate('converged', 'uint32', 1).view;
    const solverInvalidCount = builder.allocate('solver-invalid-count', 'uint32', 1).view;
    const solver = new GPUSinkhornDivergence({
      grid: GRID,
      source: builder.upload('source-mass', 'float32', inputs.source).view,
      target: builder.upload('target-mass', 'float32', inputs.destination).view,
      parameters: solverParameters.view,
      maximumIterations: 12,
      output: {
        divergence: builder.allocate('divergence', 'float32', 1).view,
        status: {converged, invalidCount: solverInvalidCount},
        crossPlan
      }
    });
    builder.graph.add(solver);

    // Only two source and two destination cells have mass, so at most four atoms are published.
    const density = builder.allocate('density', 'float32', CELL_COUNT);
    const massDiagnostics = builder.allocate('mass-diagnostics', 'float32x4', 1);
    const complete = builder.allocate('complete', 'uint32', 1);
    builder.graph.add(
      new GPUTransportMorph({
        input: {
          kind: 'sinkhorn-grid',
          grid: GRID,
          source: makeGPURasterBand(crossPlan.sourceLogMass, GRID),
          target: makeGPURasterBand(crossPlan.targetLogMass, GRID),
          sourcePotential: crossPlan.sourcePotential,
          targetPotential: crossPlan.targetPotential,
          epsilon: crossPlan.epsilon,
          sinkhornParameters: solverParameters.view,
          transportRadius: solver.transportRadius,
          converged,
          invalidCount: solverInvalidCount
        },
        parameters: morphParameters.view,
        output: {
          positions: builder.allocate('atom-positions', 'float32x2', 4).view,
          mass: builder.allocate('atom-mass', 'float32', 4).view,
          sourceRows: builder.allocate('source-rows', 'uint32', 4).view,
          targetRows: builder.allocate('target-rows', 'uint32', 4).view,
          barycentricPositions: builder.allocate('barycentric-positions', 'float32x2', CELL_COUNT)
            .view,
          projectedPositions: builder.allocate('projected-positions', 'float32x2', CELL_COUNT).view,
          validity: builder.allocate('point-validity', 'uint32', CELL_COUNT).view,
          massDiagnostics: massDiagnostics.view,
          raster: {
            density: density.view,
            validity: builder.allocate('raster-validity', 'uint32', CELL_COUNT).view
          },
          status: {
            count: builder.allocate('count', 'uint32', 1).view,
            requiredCount: builder.allocate('required-count', 'uint32', 1).view,
            overflow: builder.allocate('overflow', 'uint32', 1).view,
            complete: complete.view,
            invalidCount: builder.allocate('invalid-count', 'uint32', 1).view,
            approximation: builder.allocate('approximation', 'uint32', 1).view
          }
        }
      })
    );
    return {
      outputs: {
        density,
        massDiagnostics,
        complete,
        landmarks: builder.upload('landmarks', 'float32x2', inputs.landmarks)
      },
      update(values) {
        solverParameters.write(
          getGPUSinkhornDivergenceParameterValues({
            cellWidth: 1,
            cellHeight: 1,
            epsilon: values['epsilon']
          })
        );
        morphParameters.write(
          getGPUTransportMorphParameterValues({
            time: values['time'],
            massTolerance: 1e-3,
            grid: GRID
          })
        );
      }
    };
  },
  interaction: {
    ...scrubTime,
    resolve(pointer, state) {
      const result = scrubTime.resolve(pointer, state);
      const time = result.values?.['time'] ?? state.values['time'];
      const mass = state.peek(state.outputs.massDiagnostics)?.[3];
      const complete = state.peek(state.outputs.complete)?.[0];
      return {
        ...result,
        glyphs: [{shape: 'dot', at: [time * state.world.width, 0.17]}],
        readout: `time ${time.toFixed(2)} · mass ${mass?.toFixed(3) ?? '…'}${complete === 0 ? ' (estimate)' : ''}`
      };
    }
  },
  draw: ({outputs}) => [
    {layer: 'dots', context: true, positions: outputs.landmarks, radius: 4},
    {
      layer: 'raster',
      values: outputs.density,
      columns: COLUMNS,
      rows: ROWS,
      range: [0, 0.5],
      smoothing: true,
      fade: true
    }
  ]
});
