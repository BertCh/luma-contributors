// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUKrigingVarianceReductionParameterValues,
  GPU_KRIGING_VARIANCE_REDUCTION_PARAMETER_LENGTH,
  GPUKrigingVarianceReduction
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {defineOperationRun, type RunBuffer} from '../../define-run';
import {bindAxes} from '../../interaction';
import {parameters} from './kriging-variance-reduction.parameters';
import {addPositionGather} from './support/gather';

export default defineOperationRun({
  parameters,
  caption:
    'Synthetic targets in gray, existing sites in ink. Color shows initial gain and rings mark picks.',
  createInputs({random, world}) {
    // Like the GPU fixture, nearby candidates compete for the same targets in two separated areas.
    const observationPositions = Float32Array.of(
      0.15 * world.width,
      0.26,
      0.52 * world.width,
      0.64
    );
    const candidatePositions = new Float32Array(9 * 6 * 2);
    for (let row = 0; row < 6; row++) {
      for (let column = 0; column < 9; column++) {
        const offset = (row * 9 + column) * 2;
        candidatePositions[offset] = (0.08 + (column + 0.3 * random()) * 0.1) * world.width;
        candidatePositions[offset + 1] = 0.12 + (row + 0.3 * random()) * 0.146;
      }
    }
    const targetPositions = new Float32Array(45 * 2);
    for (let row = 0; row < 45; row++) {
      const center = row < 27 ? [0.35, 0.42] : [0.77, 0.68];
      targetPositions[2 * row] = (center[0] + (random() - 0.5) * 0.27) * world.width;
      targetPositions[2 * row + 1] = center[1] + (random() - 0.5) * 0.24;
    }
    return {observationPositions, candidatePositions, targetPositions};
  },
  build(builder, inputs, {maximumIterations}) {
    const observations = builder.upload('observations', 'float32x2', inputs.observationPositions);
    const candidates = builder.upload('candidates', 'float32x2', inputs.candidatePositions);
    const targets = builder.upload('targets', 'float32x2', inputs.targetPositions);
    const parameterBuffer = builder.allocate(
      'parameters',
      'float32',
      GPU_KRIGING_VARIANCE_REDUCTION_PARAMETER_LENGTH
    );
    const scores = builder.allocate('initial-gains', 'float32', candidates.length);
    const selectedRows = builder.allocate('selected-rows', 'uint32', maximumIterations);
    const validity = builder.allocate('validity', 'uint32', 1);
    const iterationCount = builder.allocate('iteration-count', 'uint32', 1);
    builder.graph.add(
      new GPUKrigingVarianceReduction({
        observationPositions: observations.view,
        candidatePositions: candidates.view,
        targetPositions: targets.view,
        parameters: parameterBuffer.view,
        maximumIterations,
        output: {
          varianceReduction: scores.view,
          selectedCandidateRows: selectedRows.view,
          selectedVarianceReduction: builder.allocate(
            'selected-gains',
            'float32',
            maximumIterations
          ).view,
          validity: validity.view,
          status: {
            iterationCount: iterationCount.view,
            converged: builder.allocate('converged', 'uint32', 1).view,
            iterationLimitReached: builder.allocate('iteration-limit-reached', 'uint32', 1).view
          }
        }
      })
    );
    const selected = addPositionGather(builder, selectedRows, candidates, 'selected-positions');
    return {
      outputs: {observations, candidates, targets, scores, selected, validity, iterationCount},
      update: values =>
        parameterBuffer.write(
          getGPUKrigingVarianceReductionParameterValues(
            {model: 'gaussian', sill: 1, range: values['covariance.range']},
            values.measurementErrorVariance
          )
        )
    };
  },
  rebuildOn: ['maximumIterations'],
  buildCache: 5,
  interaction: bindAxes<
    unknown,
    {validity: RunBuffer<'uint32'>; iterationCount: RunBuffer<'uint32'>}
  >(parameters, {
    kind: 'pad',
    hint: 'range and error',
    x: 'covariance.range',
    y: 'measurementErrorVariance',
    decorate(values, pointer, {outputs, peek}) {
      const validity = peek(outputs.validity)?.[0];
      const iterationCount = peek(outputs.iterationCount)?.[0];
      const selection = iterationCount === undefined ? '' : ` · picks ${iterationCount}`;
      const status = validity === 0 ? ' · unresolved' : selection;
      return {
        glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}],
        readout: `range ${values['covariance.range'].toFixed(2)} · error ${values.measurementErrorVariance.toFixed(2)}${status}`
      };
    }
  }),
  draw: ({outputs, theme}) => [
    {layer: 'dots', context: true, positions: outputs.targets, radius: 2},
    {
      layer: 'dots',
      context: true,
      positions: outputs.observations,
      radius: 4,
      color: [...theme.ink, 1]
    },
    {
      layer: 'dots',
      positions: outputs.candidates,
      values: outputs.scores,
      radius: 4.5,
      sizeByValue: true
    },
    {
      layer: 'dots',
      positions: outputs.selected,
      radius: 7,
      color: [...theme.ink, 1]
    },
    {
      layer: 'dots',
      positions: outputs.selected,
      radius: 4,
      color: theme.background
    }
  ]
});
