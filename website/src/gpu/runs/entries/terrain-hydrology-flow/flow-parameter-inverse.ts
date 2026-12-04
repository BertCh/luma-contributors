// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUFlowParameterInverseParameterValues,
  GPU_FLOW_PARAMETER_INVERSE_PARAMETER_LENGTH,
  GPUFlowParameterInverse
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun, type RunBuffer} from '../../define-run';
import {bindAxes} from '../../interaction';
import {parameters} from './flow-parameter-inverse.parameters';

const MAXIMUM_ITERATIONS = 4;
const FIELD_PLACEMENT = {origin: [0, 0], cellSize: [1, 1]} as const;
const LAG_RECTANGLE = [0.1, 0.7, 0.9, 0.9] as const;

export default defineOperationRun({
  parameters,
  caption: 'Fitted lag against the synthetic target (0.5), with loss by trial below.',
  createInputs: () => ({
    // The headless backtracking fixture predicts (lag squared, 0) along the diagonal.
    velocities: Float32Array.of(0, 0, 0, 0, 0, 0, 1, 0),
    positions: Float32Array.of(0.5, 0.5),
    directions: Float32Array.of(1, 1),
    observations: Float32Array.of(0.25, 0)
  }),
  build(builder, inputs) {
    const settings = builder.allocate(
      'parameters',
      'float32',
      GPU_FLOW_PARAMETER_INVERSE_PARAMETER_LENGTH
    );
    const fittedParameter = builder.allocate('fitted-parameter', 'float32', 1);
    const residual = builder.allocate('residual', 'float32', 1);
    const lossHistory = builder.allocate('loss-history', 'float32', MAXIMUM_ITERATIONS + 1);
    const status = (name: string) => builder.allocate(name, 'uint32', 1).view;
    builder.graph.add(
      new GPUFlowParameterInverse({
        fieldWidth: 2,
        fieldHeight: 2,
        velocities: builder.upload('velocities', 'float32x2', inputs.velocities).view,
        positions: builder.upload('positions', 'float32x2', inputs.positions).view,
        directions: builder.upload('directions', 'float32x2', inputs.directions).view,
        observedVelocities: builder.upload('observed', 'float32x2', inputs.observations).view,
        maximumIterations: MAXIMUM_ITERATIONS,
        parameters: settings.view,
        output: {
          fittedParameter: fittedParameter.view,
          residual: residual.view,
          lossHistory: lossHistory.view,
          gradient: builder.allocate('gradient', 'float32', 1).view,
          sensitivity: builder.allocate('sensitivity', 'float32', 1).view,
          validity: status('validity'),
          status: {
            iterationCount: status('iteration-count'),
            converged: status('converged'),
            iterationLimitReached: status('iteration-limit-reached'),
            invalidCount: status('invalid-count'),
            unresolvedCount: status('unresolved-count')
          }
        }
      })
    );
    return {
      outputs: {
        fittedParameter,
        residual,
        lossHistory,
        target: builder.upload('target', 'float32', Float32Array.of(0.5))
      },
      update: values =>
        settings.write(
          getGPUFlowParameterInverseParameterValues({
            fieldPlacement: FIELD_PLACEMENT,
            minimumParameter: 0,
            initialParameter: values.initialParameter,
            maximumParameter: values.maximumParameter
          })
        )
    };
  },
  interaction: bindAxes<unknown, {fittedParameter: RunBuffer; residual: RunBuffer}>(parameters, {
    kind: 'pad',
    hint: 'set lag bounds',
    x: 'initialParameter',
    y: 'maximumParameter',
    decorate: (values, _pointer, {outputs, world, peek}) => {
      const start = (0.1 + 0.8 * values.initialParameter) * world.width;
      const bound = (0.1 + 0.8 * values.maximumParameter) * world.width;
      const lag = peek(outputs.fittedParameter)?.[0];
      const residual = peek(outputs.residual)?.[0];
      return {
        glyphs: [
          {shape: 'line', from: [0.1 * world.width, 0.8], to: [bound, 0.8], dashed: true},
          {shape: 'line', from: [start, 0.75], to: [start, 0.85]},
          {shape: 'line', from: [bound, 0.75], to: [bound, 0.85]}
        ],
        readout:
          lag !== undefined && residual !== undefined
            ? `lag ${lag.toFixed(3)} · RMSE ${residual.toFixed(3)}`
            : `start ${values.initialParameter} · max ${values.maximumParameter}`
      };
    }
  }),
  draw: ({outputs, theme}) => [
    {
      layer: 'chart',
      kind: 'scatter',
      context: true,
      xValues: outputs.target,
      values: outputs.target,
      xRange: [0, 1],
      range: [0, 1],
      rectangle: LAG_RECTANGLE,
      radius: 10
    },
    {
      layer: 'chart',
      kind: 'scatter',
      xValues: outputs.fittedParameter,
      values: outputs.target,
      xRange: [0, 1],
      range: [0, 1],
      rectangle: LAG_RECTANGLE,
      radius: 5,
      color: [...theme.categories[0], 1]
    },
    {
      layer: 'chart',
      kind: 'bars',
      values: outputs.lossHistory,
      range: [0, 0.032],
      rectangle: [0.1, 0.2, 0.9, 0.62],
      color: [...theme.categories[0], 1]
    }
  ]
});
