// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUNeuralKernelSet,
  getNeuralConvolutionOutputShape
} from '@luma-contributors/analysis/analysis-core';
import {defineOperationRun} from '../../define-run';
import {bindAxes} from '../../interaction';
import {parameters} from './neural-kernel-set.parameters';

const SHAPE = {
  batchSize: 1,
  inputChannels: 1,
  outputChannels: 1,
  inputHeight: 23,
  inputWidth: 39,
  kernelHeight: 3,
  kernelWidth: 3,
  paddingY: 1,
  paddingX: 1
};
const KERNEL_TAP_COUNT = SHAPE.kernelHeight * SHAPE.kernelWidth;
const {outputHeight, outputWidth} = getNeuralConvolutionOutputShape(SHAPE);
const CELL_COUNT = outputHeight * outputWidth;

export default defineOperationRun({
  parameters,
  caption: 'Slide the filter across the signal and adjust the sampled values.',
  createInputs({random}) {
    const input = Float32Array.from({length: CELL_COUNT}, (_, index) => {
      const column = index % SHAPE.inputWidth;
      const row = Math.floor(index / SHAPE.inputWidth);
      const x = column / (SHAPE.inputWidth - 1);
      const y = row / (SHAPE.inputHeight - 1);
      return Math.sin(26 * x + 4 * Math.cos(10 * y)) * Math.sin(7 * y) * 0.85;
    });
    const weights = Float32Array.from({length: KERNEL_TAP_COUNT}, () => 0.4 + random() * 0.6);
    const total = weights.reduce((sum, weight) => sum + weight, 0);
    return {input, weights: weights.map(weight => weight / total)};
  },
  build(builder, inputs) {
    const input = builder.upload('input', 'float32', inputs.input);
    const weights = builder.upload('weights', 'float32', inputs.weights);
    const offsetValues = new Float32Array(2 * KERNEL_TAP_COUNT * CELL_COUNT);
    const modulationValues = new Float32Array(KERNEL_TAP_COUNT * CELL_COUNT);
    const offsets = builder.allocate('offsets', 'float32', offsetValues.length);
    const modulation = builder.allocate('modulation', 'float32', modulationValues.length);
    const result = builder.allocate('result', 'float32', CELL_COUNT);
    const complete = builder.allocate('complete', 'uint32', 1);
    builder.graph.add(
      new GPUNeuralKernelSet({
        kind: 'deformable-convolution',
        props: {
          device: builder.device,
          shape: SHAPE,
          input: input.view,
          weights: {format: 'float32', values: weights.view},
          offsets: offsets.view,
          modulation: modulation.view,
          output: {values: result.view, status: {complete: complete.view}}
        }
      })
    );
    return {
      outputs: {input, result},
      update(values) {
        for (let tap = 0; tap < KERNEL_TAP_COUNT; tap++) {
          const xStart = (2 * tap + 1) * CELL_COUNT;
          offsetValues.fill(values.offsets, xStart, xStart + CELL_COUNT);
        }
        offsets.write(offsetValues);
        modulation.write(modulationValues.fill(values.modulation));
      }
    };
  },
  interaction: bindAxes(parameters, {
    kind: 'pad',
    hint: 'move the filter',
    x: 'offsets',
    y: 'modulation',
    decorate: (_values, pointer) => ({glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}]})
  }),
  draw: ({outputs}) => [
    {
      layer: 'raster',
      context: true,
      values: outputs.input,
      columns: SHAPE.inputWidth,
      rows: SHAPE.inputHeight,
      ramp: 'diverging',
      range: [-1, 1]
    },
    {
      layer: 'raster',
      values: outputs.result,
      columns: outputWidth,
      rows: outputHeight,
      ramp: 'diverging',
      range: [-1, 1],
      smoothing: true
    }
  ]
});
