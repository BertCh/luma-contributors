// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPURasterGuidedFilterParameterValues,
  GPUImageSkySegmentation
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {getCellAt, getCurtainX, getSwipeResult} from '../raster-bands-indices/support/gestures';
import {parameters} from './image-sky-segmentation.parameters';

const GRID = {width: 80, height: 48};
const MODEL_SIZE = {width: 40, height: 24};
const RASTER = {columns: GRID.width, rows: GRID.height};
const PIXEL_COUNT = GRID.width * GRID.height;

function createIllustrativeWeights(random: () => number) {
  // The GPU fixture's small blue-channel classifier, with seeded biases and spatial taps.
  const weights = Float32Array.from({length: 28}, () => (random() - 0.5) * 0.035);
  weights[4] -= 0.48;
  weights[22] += 1.35;
  weights[27] -= 0.66;
  const kernelByteLength = weights.byteLength - Float32Array.BYTES_PER_ELEMENT;
  const header = new TextEncoder().encode(
    JSON.stringify({
      __metadata__: {
        layout: 'rigi-u2netp-1',
        input: 'input',
        output: 'output',
        program: JSON.stringify([
          ['conv', 'logit', 'input', 'sky', 1, 1],
          ['sigmoid', 'output', 'logit']
        ])
      },
      'sky.w': {dtype: 'F32', shape: [1, 3, 3, 3], data_offsets: [0, kernelByteLength]},
      'sky.b': {dtype: 'F32', shape: [1], data_offsets: [kernelByteLength, weights.byteLength]}
    })
  );
  const bytes = new Uint8Array(8 + header.length + weights.byteLength);
  const writer = new DataView(bytes.buffer);
  writer.setBigUint64(0, BigInt(header.length), true);
  bytes.set(header, 8);
  weights.forEach((weight, index) =>
    writer.setFloat32(8 + header.length + index * 4, weight, true)
  );
  return bytes;
}

export default defineOperationRun({
  parameters,
  rebuildOn: ['radius'],
  caption: 'Synthetic ridge and refined sky probability with illustrative weights.',
  createInputs({random}) {
    const image = new Uint32Array(PIXEL_COUNT);
    const colors = new Float32Array(4 * PIXEL_COUNT);
    for (let row = 0; row < GRID.height; row++) {
      for (let column = 0; column < GRID.width; column++) {
        const position = column / GRID.width;
        const ridge =
          25 +
          6 * Math.sin(8 * position) +
          3 * Math.sin(23 * position) +
          1.5 * Math.sin(91 * position);
        const cloud = Math.max(
          0,
          Math.sin(16 * position + 0.47 * row) * Math.cos(0.42 * row) - 0.2
        );
        const grain = (random() - 0.5) * 12;
        const [red, green, blue] = (
          row < ridge
            ? [82 + 2 * row + 90 * cloud, 155 + row + 49 * cloud, 236 - 9 * cloud]
            : [65 + 43 * cloud, 82 + 49 * cloud, 67 + 68 * cloud]
        ).map(channel => Math.round(Math.min(255, channel + grain)));
        const pixel = row * GRID.width + column;
        image[pixel] = (255 << 24) | (blue << 16) | (green << 8) | red;
        colors.set([(red / 255) ** 2.2, (green / 255) ** 2.2, (blue / 255) ** 2.2, 1], 4 * pixel);
      }
    }
    return {image, colors, weights: createIllustrativeWeights(random)};
  },
  build(builder, {image, colors, weights}, values) {
    const pixels = builder.upload('rgba', 'uint32', image);
    const regularization = builder.allocate('regularization', 'float32', 1);
    const probability = builder.allocate('sky-probability', 'float32', PIXEL_COUNT);
    const skyline = builder.allocate('skyline', 'float32', GRID.width);
    builder.graph.add(
      new GPUImageSkySegmentation({
        device: builder.device,
        grid: GRID,
        modelSize: MODEL_SIZE,
        image: {id: 'photo', format: 'uint32', storage: {kind: 'buffer', values: pixels.view}},
        weights,
        radius: values['radius'],
        parameters: regularization.view,
        output: {
          skyProbability: probability.view,
          skyMask: builder.allocate('sky-mask', 'uint32', PIXEL_COUNT).view,
          validity: builder.allocate('validity', 'uint32', PIXEL_COUNT).view,
          skylineRow: skyline.view,
          skylineValidity: builder.allocate('skyline-validity', 'uint32', GRID.width).view
        }
      })
    );
    return {
      outputs: {probability, skyline, colors: builder.upload('image-colors', 'float32x4', colors)},
      update: current =>
        regularization.write(getGPURasterGuidedFilterParameterValues(current['epsilon']))
    };
  },
  interaction: {
    kind: 'swipe',
    hint: 'reveal sky probability',
    rest: [0.5, 0.5],
    resolve(pointer, {outputs, peek, world}) {
      const cell = getCellAt(RASTER, world, pointer);
      const skyline = cell.isInside ? peek(outputs.skyline)?.[cell.column] : undefined;
      return getSwipeResult(
        pointer,
        skyline !== undefined && Number.isFinite(skyline)
          ? `Skyline row ${skyline.toFixed(1)} px`
          : 'Input / sky probability'
      );
    }
  },
  draw: ({outputs, interaction, world}) => [
    {layer: 'image', context: true, colors: outputs.colors, ...RASTER, smoothing: true},
    {
      layer: 'raster',
      values: outputs.probability,
      ...RASTER,
      ramp: 'sequential',
      range: [0, 1],
      smoothing: true,
      clip: {side: 'right', x: getCurtainX(interaction, world)}
    }
  ]
});
