// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  ENSEMBLE_RELIABILITY_PARAMETER_WORD_COUNT,
  getGPUEnsembleReliabilityParameterValues,
  GPUEnsembleReliability
} from '@luma-contributors/analysis/dataframe-analysis';
import {defineOperationRun} from '../../define-run';
import {bindAxes} from '../../interaction';
import {createChartAxes, getChartRectangle, mergeText} from '../../text';
import {parameters} from './ensemble-reliability.parameters';

const SHAPE = {cellCount: 1024, memberCount: 8, spreadBinCount: 6, probabilityBinCount: 8};
const RELIABILITY_RECTANGLE = [0.1, 0.26, 0.46, 0.9] as const;
const SPREAD_RECTANGLE = [0.61, 0.26, 0.97, 0.9] as const;
const PROBABILITY_RANGE = [0, 1] as const;
const SPREAD_RANGE = [0, 1.5] as const;
const ERROR_RANGE = [0, 2] as const;
const BIN_MARKER_RADIUS = 14;

export default defineOperationRun({
  parameters,
  caption: 'Eight synthetic Gaussian forecasts per cell with spread scaled to 70% of observations.',
  createInputs({random}) {
    const normal = () => Math.sqrt(-2 * Math.log(1 - random())) * Math.cos(2 * Math.PI * random());
    return {
      observations: Float32Array.from({length: SHAPE.cellCount}, normal),
      ensemble: Float32Array.from(
        {length: SHAPE.cellCount * SHAPE.memberCount},
        () => 0.7 * normal()
      )
    };
  },
  build(builder, inputs) {
    const {cellCount, memberCount, spreadBinCount, probabilityBinCount} = SHAPE;
    const words = builder.allocate(
      'parameters',
      'uint32',
      ENSEMBLE_RELIABILITY_PARAMETER_WORD_COUNT
    );
    const meanProbability = builder.allocate('mean-probability', 'float32', probabilityBinCount);
    const observedFrequency = builder.allocate(
      'observed-frequency',
      'float32',
      probabilityBinCount
    );
    const rootMeanSquareSpread = builder.allocate('rms-spread', 'float32', spreadBinCount);
    const rootMeanSquaredError = builder.allocate('rmse', 'float32', spreadBinCount);
    builder.graph.add(
      new GPUEnsembleReliability({
        ...SHAPE,
        ensemble: builder.upload('ensemble', 'float32', inputs.ensemble).view,
        observations: builder.upload('observations', 'float32', inputs.observations).view,
        parameters: words.view,
        output: {
          validity: builder.allocate('validity', 'uint32', cellCount).view,
          mean: builder.allocate('mean', 'float32', cellCount).view,
          standardDeviation: builder.allocate('standard-deviation', 'float32', cellCount).view,
          empiricalCRPS: builder.allocate('empirical-crps', 'float32', cellCount).view,
          gaussianCRPS: builder.allocate('gaussian-crps', 'float32', cellCount).view,
          rankHistogram: builder.allocate('rank-histogram', 'uint32', memberCount + 1).view,
          spreadSkill: {
            cellCount: builder.allocate('spread-count', 'uint32', spreadBinCount).view,
            rootMeanSquareSpread: rootMeanSquareSpread.view,
            rootMeanSquaredError: rootMeanSquaredError.view
          },
          reliability: {
            cellCount: builder.allocate('probability-count', 'uint32', probabilityBinCount).view,
            meanProbability: meanProbability.view,
            observedFrequency: observedFrequency.view
          },
          chiSquareStatistic: builder.allocate('chi-square', 'float32', 1).view,
          pValue: builder.allocate('p-value', 'float32', 1).view,
          status: {
            complete: builder.allocate('complete', 'uint32', 1).view,
            approximation: builder.allocate('approximation', 'uint32', 1).view,
            invalidCount: builder.allocate('invalid-count', 'uint32', 1).view,
            validCount: builder.allocate('valid-count', 'uint32', 1).view,
            verdict: builder.allocate('verdict', 'uint32', 1).view
          }
        }
      })
    );
    return {
      outputs: {meanProbability, observedFrequency, rootMeanSquareSpread, rootMeanSquaredError},
      update: ({threshold, spreadBinWidth}) =>
        words.write(getGPUEnsembleReliabilityParameterValues({threshold, spreadBinWidth}))
    };
  },
  interaction: bindAxes(parameters, {
    kind: 'pad',
    hint: 'threshold right, bin width up',
    x: 'threshold',
    y: 'spreadBinWidth',
    decorate: (_, pointer) => ({glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}]})
  }),
  draw: ({outputs, theme, world}) => {
    const reliabilityAxes = createChartAxes({
      rectangle: getChartRectangle(world, RELIABILITY_RECTANGLE),
      x: {range: PROBABILITY_RANGE, ticks: [0, 0.5, 1], title: 'Forecast probability'},
      y: {range: PROBABILITY_RANGE, ticks: [0, 0.5, 1], title: 'Observed frequency'}
    });
    const spreadAxes = createChartAxes({
      rectangle: getChartRectangle(world, SPREAD_RECTANGLE),
      x: {range: SPREAD_RANGE, ticks: [0, 0.5, 1, 1.5], title: 'RMS spread'},
      y: {range: ERROR_RANGE, ticks: [0, 1, 2], title: 'RMSE'}
    });
    return [
      {layer: 'text', context: true, ...mergeText(reliabilityAxes.grid, spreadAxes.grid)},
      {
        layer: 'chart',
        kind: 'scatter',
        values: outputs.observedFrequency,
        xValues: outputs.meanProbability,
        xRange: PROBABILITY_RANGE,
        range: PROBABILITY_RANGE,
        rectangle: RELIABILITY_RECTANGLE,
        color: [...theme.categories[0], 1],
        radius: BIN_MARKER_RADIUS
      },
      {
        layer: 'chart',
        kind: 'scatter',
        values: outputs.rootMeanSquaredError,
        xValues: outputs.rootMeanSquareSpread,
        xRange: SPREAD_RANGE,
        range: ERROR_RANGE,
        rectangle: SPREAD_RECTANGLE,
        color: [...theme.categories[1], 1],
        radius: BIN_MARKER_RADIUS
      },
      {layer: 'text', context: true, ...mergeText(reliabilityAxes, spreadAxes)}
    ];
  }
});
