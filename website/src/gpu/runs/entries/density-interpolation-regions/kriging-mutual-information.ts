// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUKrigingMutualInformationParameterValues,
  GPU_KRIGING_MUTUAL_INFORMATION_PARAMETER_LENGTH,
  GPUKrigingMutualInformation
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {defineOperationRun, type RunBuffer} from '../../define-run';
import {bindAxes} from '../../interaction';
import {parameters} from './kriging-mutual-information.parameters';
import {addPositionGather} from './support/gather';

export default defineOperationRun({
  parameters,
  caption:
    'Gray dots are synthetic targets. Solid ink marks existing sites. Candidate color shows initial gain in nats and rings mark greedy picks.',
  createInputs({random, world}) {
    // Adapt the determinant fixtures into two target clusters with redundant nearby candidates.
    const observationPositions = Float32Array.of(
      0.27 * world.width,
      0.41,
      0.45 * world.width,
      0.69
    );
    const targetPositions = Float32Array.from(
      [
        [0.23, 0.39],
        [0.28, 0.48],
        [0.32, 0.42],
        [0.32, 0.42],
        [0.38, 0.51],
        [0.65, 0.57],
        [0.71, 0.66],
        [0.76, 0.58],
        [0.81, 0.69]
      ].flatMap(([horizontal, vertical]) => [horizontal * world.width, vertical])
    );
    const candidatePositions = new Float32Array(9 * 6 * 2);
    for (let row = 0; row < 6; row++) {
      for (let column = 0; column < 9; column++) {
        const offset = (row * 9 + column) * 2;
        candidatePositions[offset] = (0.08 + (column + 0.25 * random()) * 0.1) * world.width;
        candidatePositions[offset + 1] = 0.13 + (row + 0.25 * random()) * 0.145;
      }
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
      GPU_KRIGING_MUTUAL_INFORMATION_PARAMETER_LENGTH
    );
    const scores = builder.allocate('initial-information', 'float32', candidates.length);
    const selectedRows = builder.allocate('selected-rows', 'uint32', maximumIterations);
    const selectedGains = builder.allocate('selected-information', 'float32', maximumIterations);
    const validity = builder.allocate('validity', 'uint32', 1);
    const iterationCount = builder.allocate('iteration-count', 'uint32', 1);

    builder.graph.add(
      new GPUKrigingMutualInformation({
        observationPositions: observations.view,
        candidatePositions: candidates.view,
        targetPositions: targets.view,
        parameters: parameterBuffer.view,
        maximumIterations,
        output: {
          mutualInformation: scores.view,
          selectedCandidateRows: selectedRows.view,
          selectedMutualInformation: selectedGains.view,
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
          getGPUKrigingMutualInformationParameterValues(
            {model: 'spherical', sill: 1, range: values['covariance.range']},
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
      const picks = iterationCount === undefined ? '' : ` · picks ${iterationCount}`;
      return {
        glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}],
        readout:
          validity === 0
            ? 'Unresolved covariance'
            : `range ${values['covariance.range'].toFixed(2)} · error ${values.measurementErrorVariance.toFixed(2)}${picks}`
      };
    }
  }),
  draw: ({outputs, theme}) => [
    {layer: 'dots', context: true, positions: outputs.targets, radius: 2.5},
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
      range: [0, 1],
      sizeByValue: true
    },
    {layer: 'dots', positions: outputs.selected, radius: 15, color: [...theme.ink, 1]},
    {layer: 'dots', positions: outputs.selected, radius: 8, color: theme.background}
  ]
});
