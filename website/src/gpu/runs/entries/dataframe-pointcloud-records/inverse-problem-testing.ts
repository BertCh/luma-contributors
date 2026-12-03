// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUFittingGradientSums} from '@luma-contributors/analysis/analysis-core';
import {FiniteDifferenceGradientCheck} from '@luma-contributors/analysis/testing/inverse-problem';
import {defineOperationRun} from '../../define-run';
import {bindAxes} from '../../interaction';
import {createChartAxes, getChartRectangle} from '../../text/index';
import {parameters} from './inverse-problem-testing.parameters';

const PARAMETER_VECTOR = [1.25, -0.5] as const;
const PLOT = [0.18, 0.28, 0.95, 0.93] as const;
const STEP_RANGE = [-2.5, 0] as const;
const REMAINDER_RANGE = [-4.5, 0.75] as const;

export default defineOperationRun({
  parameters,
  caption: 'For this synthetic least-squares model, a correct GPU gradient gives Taylor order two.',
  createInputs({world}) {
    const [first, second] = PARAMETER_VECTOR;
    const firstResidual = 2 * first - second + 1.25;
    const secondResidual = -first + 3 * second - 2.5;
    return {
      rectangle: getChartRectangle(world, PLOT),
      terms: Float32Array.of(2 * firstResidual, -firstResidual, -secondResidual, 3 * secondResidual)
    };
  },
  build(builder, {terms}) {
    const gradients = builder.upload('gradient-terms', 'float32', terms);
    const sums = builder.allocate('gradient-sums', 'float32', PARAMETER_VECTOR.length);
    builder.graph.add(
      new GPUFittingGradientSums({
        gradients: gradients.view,
        rowCount: 2,
        parameterCount: PARAMETER_VECTOR.length,
        output: {sums: sums.view}
      })
    );
    // The sweep settings are consumed by afterRun, so changing them can reuse the GPU graph.
    return {outputs: {sums}, update: () => {}};
  },
  async afterRun({inputs, outputs, upload, values: {minimumStepSize, maximumStepSize}}) {
    const bytes = await outputs.sums.buffer.readAsync();
    const gradient = new Float32Array(bytes.buffer, bytes.byteOffset, PARAMETER_VECTOR.length);
    const report = await new FiniteDifferenceGradientCheck({
      parameters: PARAMETER_VECTOR,
      gradient: () => gradient,
      objective: ([first, second]) =>
        ((2 * first - second + 1.25) ** 2 + (-first + 3 * second - 2.5) ** 2) / 2,
      minimumStepSize,
      maximumStepSize,
      stepSizeCount: 7,
      absoluteTolerance: 1e-10,
      relativeTolerance: 1e-10
    }).run();
    const steps = Float32Array.from(report.steps, step => Math.log10(step.stepSize));
    const remainders = Float32Array.from(report.steps, step =>
      Math.log10(step.taylorRemainder ?? NaN)
    );
    const [left, bottom, right, top] = inputs.rectangle;
    const points = steps.map(
      step => left + ((right - left) * (step - STEP_RANGE[0])) / (STEP_RANGE[1] - STEP_RANGE[0])
    );
    const heights = remainders.map(
      remainder =>
        bottom +
        ((top - bottom) * (remainder - REMAINDER_RANGE[0])) /
          (REMAINDER_RANGE[1] - REMAINDER_RANGE[0])
    );
    const segments = new Float32Array((steps.length - 1) * 4);
    let segmentCount = 0;
    for (let sample = 1; sample < steps.length; sample++) {
      if (!Number.isFinite(heights[sample - 1]) || !Number.isFinite(heights[sample])) continue;
      segments.set(
        [points[sample - 1], heights[sample - 1], points[sample], heights[sample]],
        segmentCount++ * 4
      );
    }
    return {
      steps: upload('log-steps', 'float32', steps),
      remainders: upload('log-remainders', 'float32', remainders),
      segments: upload('sweep-curve', 'float32x4', segments),
      segmentCount
    };
  },
  interaction: bindAxes(parameters, {
    kind: 'pad',
    hint: 'set sweep endpoints',
    x: 'maximumStepSize',
    y: {parameter: 'minimumStepSize', scale: 'logarithmic'},
    decorate: ({minimumStepSize, maximumStepSize}, pointer) => ({
      glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}],
      readout: `Steps ${minimumStepSize.toFixed(4)} to ${maximumStepSize.toFixed(3)}`
    })
  }),
  draw: ({inputs, extra, theme}) => {
    const {grid, ...labels} = createChartAxes({
      rectangle: inputs.rectangle,
      x: {
        range: [10 ** STEP_RANGE[0], 10 ** STEP_RANGE[1]],
        scale: 'log10',
        ticks: [0.01, 0.1, 1],
        title: 'Step size (log)'
      },
      y: {
        range: [10 ** REMAINDER_RANGE[0], 10 ** REMAINDER_RANGE[1]],
        scale: 'log10',
        ticks: [0.0001, 0.01, 1],
        title: 'Remainder (log)'
      }
    });
    return [
      {layer: 'text', context: true, ...grid},
      {
        layer: 'lines',
        segments: extra.segments,
        count: extra.segmentCount,
        color: [...theme.categories[0], 0.85],
        radius: 5
      },
      {
        layer: 'chart',
        kind: 'scatter',
        values: extra.remainders,
        xValues: extra.steps,
        xRange: STEP_RANGE,
        range: REMAINDER_RANGE,
        rectangle: PLOT,
        radius: 14
      },
      {layer: 'text', context: true, ...labels}
    ];
  }
});
