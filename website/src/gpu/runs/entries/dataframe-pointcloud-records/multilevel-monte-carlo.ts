// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUMultilevelMonteCarloParameterValues,
  GPUMultilevelMonteCarlo
} from '@luma-contributors/analysis/analysis-core';
import {defineOperationRun, type RunBuffer} from '../../define-run';
import {bindAxes, formatNumber} from '../../interaction';
import {createChartAxes, getChartRectangle} from '../../text';
import {parameters} from './multilevel-monte-carlo.parameters';

const LEVEL_COUNT = 3;
const MAXIMUM_SAMPLE_COUNT = 2048;
const PLOT = [0.08, 0.29, 0.96, 0.91] as const;
const SAMPLE_RANGE = [0, MAXIMUM_SAMPLE_COUNT] as const;

type MonteCarloInputs = {seed: number};
type MonteCarloOutputs = {
  sampleCount: RunBuffer<'uint32'>;
  estimate: RunBuffer<'float32'>;
  estimatedMSE: RunBuffer<'float32'>;
};

// The headless fixture's coupled sign model, with variance in both corrections.
const MODEL_WGSL = /* wgsl */ `
fn evaluateMonteCarloModel(level: u32, key: MultilevelMonteCarloKey) -> f32 {
  let word = counterRandomUint32(multilevelMonteCarloRandomKey(key, 9u, 0u));
  let signValue = select(-1.0, 1.0, word >= 0x80000000u);
  if (level == 0u) { return 2.0 + 4.0 * signValue; }
  if (level == 1u) { return 5.0 + 5.0 * signValue; }
  return 8.0 + 7.0 * signValue;
}`;

export default defineOperationRun<MonteCarloInputs, MonteCarloOutputs>({
  parameters,
  caption: 'Synthetic payoffs with exact finest mean 8. The costs slider prices the middle model.',
  createInputs: ({seed}) => ({seed: seed >>> 0}),
  build(builder, {seed}) {
    const settings = builder.allocate('settings', 'uint32', 4 + LEVEL_COUNT);
    const sampleCount = builder.allocate('sample-count', 'uint32', LEVEL_COUNT);
    const estimate = builder.allocate('estimate', 'float32', 1);
    const estimatedMSE = builder.allocate('estimated-mse', 'float32', 1);
    builder.graph.add(
      new GPUMultilevelMonteCarlo({
        levelCount: LEVEL_COUNT,
        pilotSampleCount: 131,
        maximumSampleCount: MAXIMUM_SAMPLE_COUNT,
        modelWGSL: MODEL_WGSL,
        parameters: settings.view,
        output: {
          mean: builder.allocate('mean', 'float32', LEVEL_COUNT).view,
          variance: builder.allocate('variance', 'float32', LEVEL_COUNT).view,
          pilotVariance: builder.allocate('pilot-variance', 'float32', LEVEL_COUNT).view,
          sampleCount: sampleCount.view,
          estimate: estimate.view,
          estimatedMSE: estimatedMSE.view,
          estimatedCost: builder.allocate('estimated-cost', 'float32', 1).view,
          controlCoefficient: builder.allocate('control-coefficient', 'float32', 1).view,
          validity: builder.allocate('validity', 'uint32', 1).view,
          status: {
            invalidCount: builder.allocate('invalid-count', 'uint32', 1).view,
            approximation: builder.allocate('approximation', 'uint32', 1).view
          }
        }
      })
    );
    return {
      outputs: {sampleCount, estimate, estimatedMSE},
      update: ({targetMSE, costs}) => {
        settings.write(
          getGPUMultilevelMonteCarloParameterValues({seed, targetMSE, costs: [1, costs, 32]})
        );
      }
    };
  },
  interaction: bindAxes(parameters, {
    kind: 'pad',
    hint: 'shift path allocation',
    x: {parameter: 'targetMSE', scale: 'logarithmic'},
    y: {parameter: 'costs', scale: 'logarithmic'},
    decorate(_values, pointer, {outputs, peek}) {
      const estimate = peek(outputs.estimate)?.[0];
      const estimatedMSE = peek(outputs.estimatedMSE)?.[0];
      return {
        glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}],
        readout:
          estimate === undefined || estimatedMSE === undefined
            ? 'Reading estimate…'
            : `Mean ${formatNumber(estimate, 2)} · MSE ${formatNumber(estimatedMSE, 3)}`
      };
    }
  }),
  draw: ({outputs, world}) => {
    const {grid, ...labels} = createChartAxes({
      rectangle: getChartRectangle(world, PLOT),
      x: {categories: ['Base L0', 'L1 - L0', 'L2 - L1']},
      y: {range: SAMPLE_RANGE, ticks: [0, 1024, 2048], title: 'Production paths'}
    });
    return [
      {layer: 'text', context: true, ...grid},
      {
        layer: 'chart',
        kind: 'bars',
        values: outputs.sampleCount,
        rectangle: PLOT,
        range: SAMPLE_RANGE,
        color: [0.12, 0.65, 0.67, 1]
      },
      {layer: 'text', context: true, ...labels}
    ];
  }
});
