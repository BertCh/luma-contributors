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

const CANDIDATE_COLUMNS = 9;
const CANDIDATE_ROWS = 6;
// A fixed color scale keeps changes in the magnitude of the gains visible across runs.
const GAIN_RANGE = [0, 15] as const;

export default defineOperationRun({
  parameters,
  caption:
    'Cell color shows the initial gain for each candidate. Rings mark greedy picks. Small dots are targets and large dots are existing sites.',
  createInputs({random, world, pixelRows = 540}) {
    // Like the GPU fixture, nearby candidates compete for the same targets in two separated areas.
    const observationPositions = Float32Array.of(
      0.15 * world.width,
      0.26,
      0.52 * world.width,
      0.64
    );
    // One evaluated candidate per cell, ordered north to south for the raster layer.
    const candidatePositions = new Float32Array(CANDIDATE_COLUMNS * CANDIDATE_ROWS * 2);
    for (let row = 0; row < CANDIDATE_ROWS; row++) {
      for (let column = 0; column < CANDIDATE_COLUMNS; column++) {
        const offset = (row * CANDIDATE_COLUMNS + column) * 2;
        candidatePositions[offset] = ((column + 0.5) / CANDIDATE_COLUMNS) * world.width;
        candidatePositions[offset + 1] = 1 - (row + 0.5) / CANDIDATE_ROWS;
      }
    }
    const targetPositions = new Float32Array(45 * 2);
    for (let row = 0; row < 45; row++) {
      const center = row < 27 ? [0.35, 0.42] : [0.77, 0.68];
      targetPositions[2 * row] = (center[0] + (random() - 0.5) * 0.27) * world.width;
      targetPositions[2 * row + 1] = center[1] + (random() - 0.5) * 0.24;
    }
    return {
      observationPositions,
      candidatePositions,
      targetPositions,
      symbolScale: Math.max(0.4, pixelRows / 540)
    };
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
      outputs: {observations, targets, scores, selected, validity, iterationCount},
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
  draw: ({inputs: {symbolScale}, outputs, theme}) => [
    {
      layer: 'raster',
      values: outputs.scores,
      columns: CANDIDATE_COLUMNS,
      rows: CANDIDATE_ROWS,
      range: GAIN_RANGE
    },
    {layer: 'dots', context: true, positions: outputs.targets, radius: 3 * symbolScale},
    {
      layer: 'dots',
      context: true,
      positions: outputs.observations,
      radius: 6 * symbolScale,
      color: [...theme.ink, 1]
    },
    {
      layer: 'dots',
      positions: outputs.selected,
      radius: 23 * symbolScale,
      color: [...theme.ink, 1]
    },
    {
      layer: 'dots',
      positions: outputs.selected,
      radius: 16 * symbolScale,
      color: theme.background
    }
  ]
});
