// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUSpatialPanelErrorRandomEffectsParameterValues,
  GPU_PANEL_ERROR_RANDOM_EFFECTS_PARAMETER_LENGTH,
  GPU_PANEL_ERROR_RANDOM_EFFECTS_SUMMARY as SUMMARY,
  GPU_PANEL_ERROR_RANDOM_EFFECTS_SUMMARY_LENGTH,
  GPUSpatialPanelErrorRandomEffectsMaximumLikelihood
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {defineOperationRun, type RunBuffer} from '../../define-run';
import {bindAxes} from '../../interaction';
import {createChartAxes, getChartRectangle, mergeText} from '../../text';
import {parameters} from './spatial-panel-error-random-effects-ml.parameters';

// The asymmetric headless fixture, with four entities observed over three periods.
const PERIOD_COUNT = 3;
const PREDICTOR_COUNT = 2;
const COEFFICIENT_COUNT = PREDICTOR_COUNT + 1;
const OBSERVED_RECTANGLE = [0.1, 0.24, 0.46, 0.87] as const;
const COVARIANCE_RECTANGLE = [0.6, 0.24, 0.96, 0.87] as const;
const OBSERVED_RANGE = [-3, 16] as const;
const COVARIANCE_RANGE = [-0.1, 1.5] as const;

export default defineOperationRun({
  parameters,
  caption: 'Synthetic panel responses on the left. Time-clustered covariance on the right.',
  createInputs: () => ({
    predictors: Float32Array.of(
      -3,
      1,
      0,
      -2,
      2,
      3,
      1,
      -1,
      -1,
      2,
      1,
      0,
      3,
      -1,
      -2,
      1,
      0,
      -1,
      3,
      2,
      -1,
      -2,
      2,
      0
    ),
    response: Float32Array.of(-2, 4, 12, 9, 1, 5, 15, 3, 1, 7, 3, 13),
    offsets: Uint32Array.of(0, 2, 3, 4, 5),
    neighbors: Uint32Array.of(1, 3, 2, 3, 0),
    weights: Float32Array.of(0.75, 0.25, 0.5, 0.75, 0.25)
  }),
  build(builder, inputs) {
    const response = builder.upload('response', 'float32', inputs.response);
    const profile = builder.allocate(
      'profile',
      'float32',
      GPU_PANEL_ERROR_RANDOM_EFFECTS_PARAMETER_LENGTH
    );
    const summary = builder.allocate(
      'summary',
      'float32',
      GPU_PANEL_ERROR_RANDOM_EFFECTS_SUMMARY_LENGTH
    );
    const covariance = builder.allocate('covariance', 'float32', COEFFICIENT_COUNT ** 2);
    builder.graph.add(
      new GPUSpatialPanelErrorRandomEffectsMaximumLikelihood({
        predictors: builder.upload('predictors', 'float32', inputs.predictors).view,
        response: response.view,
        periodCount: PERIOD_COUNT,
        predictorCount: PREDICTOR_COUNT,
        weights: {
          offsets: builder.upload('offsets', 'uint32', inputs.offsets).view,
          neighbors: builder.upload('neighbors', 'uint32', inputs.neighbors).view,
          weights: builder.upload('weights', 'float32', inputs.weights).view
        },
        parameters: profile.view,
        output: {
          coefficients: builder.allocate('coefficients', 'float32', COEFFICIENT_COUNT).view,
          summary: summary.view,
          clusteredCovariance: {
            axis: 'time',
            matrix: covariance.view,
            validity: builder.allocate('covariance-validity', 'uint32', 1).view
          },
          status: {
            code: builder.allocate('code', 'uint32', 1).view,
            converged: builder.allocate('converged', 'uint32', 1).view,
            iterationCount: builder.allocate('iteration-count', 'uint32', 1).view,
            iterationLimitReached: builder.allocate('iteration-limit-reached', 'uint32', 1).view,
            approximation: builder.allocate('approximation', 'uint32', 1).view
          }
        }
      })
    );
    return {
      outputs: {response, summary, covariance},
      update: ({maximumScaledLambda, maximumVarianceRatio}) =>
        profile.write(
          getGPUSpatialPanelErrorRandomEffectsParameterValues({
            maximumScaledLambda,
            maximumVarianceRatio
          })
        )
    };
  },
  interaction: bindAxes<unknown, {summary: RunBuffer<'float32'>}>(parameters, {
    kind: 'pad',
    hint: 'adjust search bounds',
    x: 'maximumScaledLambda',
    y: 'maximumVarianceRatio',
    decorate: (_values, pointer, {outputs, peek}) => {
      const summary = peek(outputs.summary);
      return {
        glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}],
        readout:
          summary && Number.isFinite(summary[SUMMARY.lambda])
            ? `λ ${summary[SUMMARY.lambda].toFixed(2)} · variance ratio ${summary[SUMMARY.varianceRatio].toFixed(2)}`
            : undefined
      };
    }
  }),
  draw: ({outputs, world}) => {
    const observed = createChartAxes({
      rectangle: getChartRectangle(world, OBSERVED_RECTANGLE),
      y: {range: OBSERVED_RANGE, ticks: [0, 8, 16], title: 'Observed response'}
    });
    const covariance = createChartAxes({
      rectangle: getChartRectangle(world, COVARIANCE_RECTANGLE),
      y: {range: COVARIANCE_RANGE, ticks: [0, 0.5, 1, 1.5], title: 'Clustered covariance'}
    });
    return [
      {layer: 'text', ...mergeText(observed.grid, covariance.grid)},
      {
        layer: 'chart',
        kind: 'bars',
        context: true,
        values: outputs.response,
        rectangle: OBSERVED_RECTANGLE,
        range: OBSERVED_RANGE
      },
      {
        layer: 'chart',
        kind: 'bars',
        values: outputs.covariance,
        rectangle: COVARIANCE_RECTANGLE,
        range: COVARIANCE_RANGE
      },
      {layer: 'text', ...mergeText(observed, covariance)}
    ];
  }
});
