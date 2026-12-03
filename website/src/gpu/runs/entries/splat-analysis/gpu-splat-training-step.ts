// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getGPUAdamStepParameterValues} from '@luma-contributors/analysis/analysis-core';
import {
  getGPUSplatTrainingStepWeightValues,
  GPUSplatTrainingStep,
  type GPUSplatTrainingSplat
} from '@luma-contributors/analysis/splat-analysis';
import {defineOperationRun, type RunBuffer} from '../../define-run';
import {bindAxes} from '../../interaction';
import {allocateSplatStatus} from './_lib/graph';
import {parameters} from './gpu-splat-training-step.parameters';

function createInputs({aspect}: {aspect: number}) {
  const height = 40;
  const width = Math.min(112, Math.max(40, Math.round(height * aspect)));
  // As in the GPU gradient-check fixture, packed source order differs from depth order.
  const splats = [
    {color: [0.32, 0.26, 0.63], opacity: 0.58, mean: [0.64 * width, 23], covariance: [94, -26, 52]},
    {color: [0.62, 0.3, 0.16], opacity: 0.68, mean: [0.48 * width, 16], covariance: [38, 9, 30]},
    {color: [0.26, 0.55, 0.35], opacity: 0.52, mean: [0.34 * width, 24], covariance: [66, 21, 47]}
  ] as const satisfies readonly GPUSplatTrainingSplat[];
  const depths = Float32Array.of(2, -1, 0.5);
  const initialWeights = Float32Array.from(
    splats.flatMap(splat => Array.from(getGPUSplatTrainingStepWeightValues(splat)))
  );

  // Generate only the supervision image here. The graph renders and fits the initial splats.
  const referenceColors = [
    [0.15, 0.43, 1],
    [1, 0.47, 0.12],
    [0.09, 0.86, 0.67]
  ];
  const farToNear = [0, 2, 1] as const;
  const targetColors = new Float32Array(width * height * 3);
  for (let row = 0; row < height; row++) {
    for (let column = 0; column < width; column++) {
      const firstChannel = 3 * (row * width + column);
      for (const index of farToNear) {
        const {mean, covariance, opacity} = splats[index];
        const [varianceX, covarianceXY, varianceY] = covariance;
        const horizontal = column + 0.5 - mean[0];
        const vertical = row + 0.5 - mean[1];
        const squaredDistance =
          (varianceY * horizontal ** 2 -
            2 * covarianceXY * horizontal * vertical +
            varianceX * vertical ** 2) /
          (varianceX * varianceY - covarianceXY ** 2);
        const alpha = squaredDistance <= 16 ? opacity * Math.exp(-squaredDistance / 2) : 0;
        for (let channel = 0; channel < 3; channel++) {
          const word = firstChannel + channel;
          targetColors[word] += alpha * (referenceColors[index][channel] - targetColors[word]);
        }
      }
    }
  }
  return {width, height, depths, initialWeights, targetColors};
}

export default defineOperationRun({
  parameters,
  caption:
    'One Adam update from deterministic illustrative weights. The readout compares mean RGB L1.',
  createInputs,
  build(builder, inputs) {
    const {width, height, initialWeights} = inputs;
    const weightCount = initialWeights.length;
    const targetColors = builder.upload('supervision', 'float32x3', inputs.targetColors);
    const depths = builder.upload('depths', 'float32', inputs.depths);
    const settings = builder.upload('adam-settings', 'float32', getGPUAdamStepParameterValues());
    const weights = builder.upload('weights', 'float32', initialWeights);
    const firstMoment = builder.allocate('first-moment', 'float32', weightCount);
    const secondMoment = builder.allocate('second-moment', 'float32', weightCount);
    const lossHistory = builder.allocate('loss-history', 'float32', 2);
    const optimizerStatus = allocateSplatStatus(builder, 'adam', [
      'iterationCount',
      'converged',
      'iterationLimitReached',
      'invalidCount'
    ]);
    const status = allocateSplatStatus(builder, 'raster', [
      'complete',
      'invalidCount',
      'candidateOverflow',
      'approximation'
    ]);
    const renderedColors = builder.allocate('render', 'float32x3', width * height);
    const props = {
      search: 'exhaustive' as const,
      width,
      height,
      depths: depths.view,
      targetColors: targetColors.view,
      maximumIterations: 1,
      optimizerParameters: settings.view,
      output: {
        renderedColors: renderedColors.view,
        loss: builder.allocate('loss', 'float32', 1).view,
        gradients: builder.allocate('physical-gradients', 'float32', weightCount).view,
        optimizerGradients: builder.allocate('optimizer-gradients', 'float32', weightCount).view,
        status: status.views,
        optimizer: {
          weights: weights.view,
          firstMoment: firstMoment.view,
          secondMoment: secondMoment.view,
          lossHistory: lossHistory.view,
          status: optimizerStatus.views
        }
      }
    };
    builder.graph.add(new GPUSplatTrainingStep({...props, id: 'fit'}));
    // The shared one-update budget makes the second pass score the projected weights.
    builder.graph.add(new GPUSplatTrainingStep({...props, id: 'score'}));
    const zeroMoments = new Float32Array(weightCount);
    const zeroStatus = Uint32Array.of(0);
    return {
      outputs: {renderedColors, targetColors, lossHistory},
      update({learningRate, epsilon}) {
        settings.write(getGPUAdamStepParameterValues({learningRate, epsilon}));
        weights.write(initialWeights);
        firstMoment.write(zeroMoments);
        secondMoment.write(zeroMoments);
        for (const buffer of Object.values(optimizerStatus.buffers)) buffer.write(zeroStatus);
      }
    };
  },
  interaction: bindAxes<unknown, {lossHistory: RunBuffer<'float32'>}>(parameters, {
    kind: 'pad',
    hint: 'tune Adam',
    x: 'learningRate',
    y: {parameter: 'epsilon', scale: 'logarithmic'},
    decorate(_values, pointer, {outputs, peek}) {
      const loss = peek(outputs.lossHistory);
      return {
        glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}],
        readout: loss ? `L1 ${loss[0].toFixed(4)} → ${loss[1].toFixed(4)}` : 'Mean RGB L1 …'
      };
    }
  }),
  draw: ({inputs: {width, height}, outputs}) => [
    {
      layer: 'image',
      colors: outputs.targetColors,
      columns: width,
      rows: height,
      smoothing: true,
      context: true
    },
    {layer: 'image', colors: outputs.renderedColors, columns: width, rows: height, smoothing: true}
  ]
});
