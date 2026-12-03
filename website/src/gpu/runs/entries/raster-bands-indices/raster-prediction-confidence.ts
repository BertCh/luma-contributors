// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPURasterPredictionConfidenceParameterValues,
  GPURasterPredictionConfidence,
  makeGPURasterBand,
  makeGPURasterMetadata
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun, type RunBuffer} from '../../define-run';
import {bindAxes, formatNumber} from '../../interaction';
import {createChartAxes, getChartRectangle} from '../../text';
import {parameters} from './raster-prediction-confidence.parameters';

const COLUMNS = 56;
const ROWS = 40;
const CELL_COUNT = COLUMNS * ROWS;
const MAP_FRACTION = 0.58;
const PLOT = [0.62, 0.27, 0.95, 0.85] as const;
const CONFIDENCE_RANGE = [0.5, 1] as const;
const UNIT_RANGE = [0, 1] as const;

export default defineOperationRun({
  parameters,
  rebuildOn: ['binCount'],
  caption:
    'Two synthetic models. The map shows normalized entropy. Dots compare confidence with accuracy.',
  createInputs({random}) {
    const scores = [new Float32Array(CELL_COUNT), new Float32Array(CELL_COUNT)];
    const labels = new Uint32Array(CELL_COUNT);
    const baseline = new Float32Array(CELL_COUNT);
    // Offset the members' logits as in the fit fixture, and shift their decision boundaries.
    for (let cell = 0; cell < CELL_COUNT; cell++) {
      const horizontal = ((cell % COLUMNS) + 0.5) / (COLUMNS * MAP_FRACTION);
      const vertical = (Math.floor(cell / COLUMNS) + 0.5) / ROWS;
      const score = 9 * (vertical - 0.5) + 2.2 * Math.sin(7 * horizontal + 3 * vertical);
      const offset = 0.7 + 0.6 * Math.cos(9 * horizontal - 5 * vertical);
      baseline[cell] = 10000;
      scores[0][cell] = 10000 + score - offset;
      scores[1][cell] = 10000 + score + offset;
      // Draw illustrative reference labels from a softer probability field.
      labels[cell] = Number(random() < 1 / (1 + Math.exp(-score / 3.2)));
    }
    return {scores, baseline, labels};
  },
  build(builder, inputs, {binCount}) {
    const grid = makeGPURasterMetadata({width: COLUMNS, height: ROWS});
    const baseline = makeGPURasterBand(
      builder.upload('baseline', 'float32', inputs.baseline).view,
      grid,
      {id: 'baseline'}
    );
    const input = inputs.scores.map((scores, index) => [
      baseline,
      makeGPURasterBand(builder.upload(`member-${index}`, 'float32', scores).view, grid, {
        id: `member-${index}`
      })
    ]);
    const labels = builder.upload('reference', 'uint32', inputs.labels);
    const controls = builder.allocate('temperature-parameters', 'float32', 3);
    const normalizedEntropy = builder.allocate('normalized-entropy', 'float32', CELL_COUNT);
    const meanConfidence = builder.allocate('mean-confidence', 'float32', binCount);
    const accuracy = builder.allocate('accuracy', 'float32', binCount);
    const temperature = builder.allocate('temperature', 'float32', 1);
    const expectedCalibrationError = builder.allocate('expected-calibration-error', 'float32', 1);
    const floats = (name: string, length = CELL_COUNT) =>
      builder.allocate(name, 'float32', length).view;
    const integers = (name: string, length = CELL_COUNT) =>
      builder.allocate(name, 'uint32', length).view;
    builder.graph.add(
      new GPURasterPredictionConfidence({
        grid,
        input,
        inputKind: 'logit',
        calibration: {
          reference: makeGPURasterBand(labels.view, grid, {id: 'reference'}),
          binCount,
          temperatureScaling: {parameters: controls.view, maximumIterations: 8}
        },
        output: {
          argmaxClass: integers('argmax-class'),
          maximumProbability: floats('maximum-probability'),
          margin: floats('margin'),
          normalizedEntropy: normalizedEntropy.view,
          validity: integers('validity'),
          ensemble: {
            meanProbability: floats('mean-probability', 2 * CELL_COUNT),
            predictiveEntropy: floats('predictive-entropy'),
            expectedEntropy: floats('expected-entropy'),
            mutualInformation: floats('mutual-information'),
            variationRatio: floats('variation-ratio')
          },
          calibration: {
            binCounts: integers('bin-counts', binCount),
            meanConfidence: meanConfidence.view,
            accuracy: accuracy.view,
            validCount: integers('valid-count', 1),
            expectedCalibrationError: expectedCalibrationError.view,
            maximumCalibrationError: floats('maximum-calibration-error', 1),
            brierScore: floats('brier-score', 1),
            temperatureScaling: {
              temperature: temperature.view,
              negativeLogLikelihood: floats('negative-log-likelihood', 1),
              status: {
                validity: integers('fit-validity', 1),
                iterationCount: integers('iteration-count', 1),
                converged: integers('converged', 1),
                iterationLimitReached: integers('iteration-limit-reached', 1)
              }
            }
          }
        }
      })
    );
    return {
      outputs: {
        labels,
        normalizedEntropy,
        meanConfidence,
        accuracy,
        temperature,
        expectedCalibrationError
      },
      update: ({maximumTemperature}) =>
        controls.write(
          getGPURasterPredictionConfidenceParameterValues({
            minimumTemperature: 0.25,
            maximumTemperature,
            tolerance: 0.05
          })
        )
    };
  },
  interaction: bindAxes<
    unknown,
    {temperature: RunBuffer<'float32'>; expectedCalibrationError: RunBuffer<'float32'>}
  >(parameters, {
    kind: 'pad',
    hint: 'cap fit temperature',
    x: 'maximumTemperature',
    decorate: (_, pointer, {outputs, peek}) => {
      const temperature = peek(outputs.temperature)?.[0];
      const error = peek(outputs.expectedCalibrationError)?.[0];
      return {
        glyphs: [{shape: 'crosshair', at: [pointer.x, 0.5]}],
        readout:
          temperature !== undefined && error !== undefined
            ? `Fit ${formatNumber(temperature)} · ECE ${formatNumber(error)}`
            : undefined
      };
    }
  }),
  draw: ({outputs, world, theme}) => {
    const rectangle = getChartRectangle(world, PLOT);
    const [left, bottom, right, top] = rectangle;
    const axes = createChartAxes({
      rectangle,
      x: {range: CONFIDENCE_RANGE, ticks: [0.5, 1], title: 'Confidence'},
      y: {range: UNIT_RANGE, ticks: [0, 0.5, 1], title: 'Accuracy'}
    });
    const clip = {side: 'left', x: world.width * MAP_FRACTION} as const;
    return [
      {layer: 'raster', values: outputs.labels, columns: COLUMNS, rows: ROWS, clip, context: true},
      {
        layer: 'raster',
        values: outputs.normalizedEntropy,
        columns: COLUMNS,
        rows: ROWS,
        clip,
        range: UNIT_RANGE,
        smoothing: true
      },
      {
        layer: 'text',
        ...axes.grid,
        rules: [
          ...(axes.grid.rules ?? []),
          {from: [left, (bottom + top) / 2], to: [right, top], tone: 'muted'}
        ]
      },
      {
        layer: 'chart',
        kind: 'scatter',
        values: outputs.accuracy,
        xValues: outputs.meanConfidence,
        xRange: CONFIDENCE_RANGE,
        range: UNIT_RANGE,
        rectangle: PLOT,
        color: [...theme.categories[0], 1],
        radius: 12
      },
      {layer: 'text', ...axes}
    ];
  }
});
