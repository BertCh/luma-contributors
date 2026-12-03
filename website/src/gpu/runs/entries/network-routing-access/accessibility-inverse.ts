// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUAccessibilityInverseParameterValues,
  GPU_ACCESSIBILITY_INVERSE_PARAMETER_LENGTH,
  GPUAccessibilityInverse
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {defineOperationRun} from '../../define-run';
import {parameters} from './accessibility-inverse.parameters';

const MAXIMUM_ITERATIONS = 32;
const FACILITY_COUNT = 2;
const DISTANCE_SMOOTHING = 0.015;
const OBSERVED_TEMPERATURE = 0.06;
const INITIAL_SITE = [0.39, 0.43] as const; // Canvas fractions, y down.

export default defineOperationRun({
  parameters,
  caption: 'Synthetic distances, starting sites, fitted sites and GPU loss by Adam update.',
  createInputs({world}) {
    const columns = 24;
    const rows = 13;
    const positions = new Float32Array(2 * columns * rows);
    const observations = new Float32Array(columns * rows);
    const initialFacilities = Float32Array.of(
      INITIAL_SITE[0] * world.width,
      1 - INITIAL_SITE[1],
      0.62 * world.width,
      0.83
    );
    // The headless twin experiment uses the same normalized soft minimum to synthesize observations.
    for (let row = 0; row < rows; row++) {
      for (let column = 0; column < columns; column++) {
        const index = row * columns + column;
        const x = Math.fround(((column + 0.5) / columns) * world.width);
        const y = Math.fround(0.43 + (0.5 * (row + 0.5)) / rows);
        positions.set([x, y], 2 * index);
        const first = Math.hypot(x - 0.25 * world.width, y - 0.73, DISTANCE_SMOOTHING);
        const second = Math.hypot(x - 0.76 * world.width, y - 0.64, DISTANCE_SMOOTHING);
        observations[index] =
          Math.min(first, second) -
          OBSERVED_TEMPERATURE *
            Math.log1p(Math.expm1(-Math.abs(first - second) / OBSERVED_TEMPERATURE) / 2);
      }
    }
    return {positions, observations, initialFacilities};
  },
  build(builder, inputs) {
    const positions = builder.upload('positions', 'float32x2', inputs.positions);
    const observed = builder.upload('observed-accessibility', 'float32', inputs.observations);
    const initial = builder.upload('initial-facilities', 'float32x2', inputs.initialFacilities);
    const settings = builder.allocate(
      'parameters',
      'float32',
      GPU_ACCESSIBILITY_INVERSE_PARAMETER_LENGTH
    );
    const facilities = builder.allocate('facilities', 'float32x2', FACILITY_COUNT);
    const residual = builder.allocate('residual', 'float32', 1);
    const lossHistory = builder.allocate('loss-history', 'float32', MAXIMUM_ITERATIONS + 1);
    const iterationCount = builder.allocate('iteration-count', 'uint32', 1);
    builder.graph.add(
      new GPUAccessibilityInverse({
        positions: positions.view,
        observedAccessibility: observed.view,
        initialFacilities: initial.view,
        parameters: settings.view,
        maximumIterations: MAXIMUM_ITERATIONS,
        output: {
          facilities: facilities.view,
          gradients: builder.allocate('gradients', 'float32x2', FACILITY_COUNT).view,
          residual: residual.view,
          lossHistory: lossHistory.view,
          validity: builder.allocate('validity', 'uint32', 1).view,
          status: {
            iterationCount: iterationCount.view,
            converged: builder.allocate('converged', 'uint32', 1).view,
            iterationLimitReached: builder.allocate('iteration-limit-reached', 'uint32', 1).view,
            invalidCount: builder.allocate('invalid-count', 'uint32', 1).view,
            unresolvedCount: builder.allocate('unresolved-count', 'uint32', 1).view,
            approximation: builder.allocate('approximation', 'uint32', 1).view
          }
        }
      })
    );
    return {
      outputs: {positions, observed, initial, facilities, residual, lossHistory, iterationCount},
      update(values) {
        initial.write(inputs.initialFacilities);
        settings.write(
          getGPUAccessibilityInverseParameterValues({
            temperature: values.temperature,
            distanceSmoothing: DISTANCE_SMOOTHING,
            learningRate: values.learningRate,
            lossTolerance: 0
          })
        );
      }
    };
  },
  interaction: {
    kind: 'drag',
    hint: 'move a starting site',
    rest: INITIAL_SITE,
    resolve(pointer, {inputs, outputs, world, peek}) {
      const x = Math.fround(world.width * Math.max(0.04, Math.min(0.96, pointer.unitX)));
      const y = Math.fround(Math.max(0.43, Math.min(0.93, pointer.y)));
      const rerun = x !== inputs.initialFacilities[0] || y !== inputs.initialFacilities[1];
      if (rerun) inputs.initialFacilities.set([x, y]);
      const residual = peek(outputs.residual)?.[0];
      const iterationCount = peek(outputs.iterationCount)?.[0];
      return {
        rerun,
        glyphs: [{shape: 'ring', at: [x, y], radius: 0.027}],
        readout: Number.isFinite(residual)
          ? `RMSE ${residual?.toFixed(3)} · ${iterationCount ?? '…'} updates`
          : 'Drag to refit from a new start'
      };
    }
  },
  draw: ({outputs, theme}) => [
    {
      layer: 'dots',
      context: true,
      positions: outputs.positions,
      values: outputs.observed,
      range: [0, 0.55],
      radius: 5,
      sizeByValue: true
    },
    {
      layer: 'dots',
      context: true,
      positions: outputs.initial,
      radius: 7,
      color: [...theme.ink, 0.65]
    },
    {layer: 'dots', positions: outputs.facilities, radius: 14, color: [...theme.categories[0], 1]},
    {
      layer: 'chart',
      kind: 'line',
      values: outputs.lossHistory,
      rectangle: [0.08, 0.18, 0.92, 0.38],
      color: [...theme.categories[0], 1],
      radius: 5
    }
  ]
});
