// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getMultiviewDepthWeightLayout,
  GPUImageMultiviewDepth
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun, type RunBuilder} from '../../define-run';
import {getPixelAt, getPixelBox} from './_lib/embedding';
import {parameters} from './image-multiview-depth.parameters';

const HEIGHT = 14;

function uploadIllustrativeWeights(builder: RunBuilder) {
  // Use the fixture's bounded random initialization and bias seeds at the public Small shapes.
  const {tensors, shardLengths} = getMultiviewDepthWeightLayout();
  const biases: Record<string, readonly number[]> = {
    'model.cam_dec.fc_qvec.bias': [0.2, -0.4, 0.7, 0.9],
    'model.cam_dec.fc_t.bias': [1, 2, 3],
    'model.cam_dec.fc_fov.0.bias': [1.1, 0.7],
    'model.head.scratch.output_conv2.2.bias': [-0.2, 0.3]
  };
  let state = 19237;
  return shardLengths.map((length, shard) => {
    const weights = new Float32Array(length);
    for (const tensor of tensors) {
      if (tensor.shard !== shard) continue;
      const {name, shape, offset} = tensor;
      const fanIn = tensor.length / shape[0];
      const gain = name.endsWith('.gamma')
        ? 0.85
        : Number(name.endsWith('.weight') && shape.length === 1);
      const scale = shape.length === 1 ? 0.2 : 1.1 / Math.sqrt(fanIn);
      for (let index = offset; index < offset + tensor.length; index++) {
        state ^= state << 13;
        state ^= state >>> 17;
        state ^= state << 5;
        weights[index] = gain + ((state >>> 0) / 2 ** 32 - 0.5) * scale;
      }
      if (biases[name]) weights.set(biases[name], offset);
    }
    return builder.upload(`weights-${shard}`, 'float32', weights).view;
  });
}

export default defineOperationRun({
  parameters,
  rebuildOn: ['grid.width', 'viewCount'],
  caption: 'Synthetic RGB views, stacked top to bottom. Illustrative weights.',
  createInputs: () => null,
  build(builder, _inputs, values) {
    const width = values['grid.width'];
    const viewCount = values.viewCount;
    const plane = width * HEIGHT;
    const pixelCount = plane * viewCount;
    const colors = new Float32Array(pixelCount * 4);
    const band = (id: string, channel: number) => {
      const samples = Float32Array.from({length: pixelCount}, (_, pixel) => {
        const viewIndex = Math.floor(pixel / plane);
        const x = ((pixel % width) + 0.5) / width;
        const y = (Math.floor((pixel % plane) / width) + 0.5) / HEIGHT;
        const distance = Math.hypot(x - 0.32 - 0.15 * viewIndex, y - 0.45);
        const subject = Math.max(0, 1 - distance * 3.5);
        const value = 0.13 + 0.23 * x + 0.14 * y + (0.43 - 0.14 * channel) * subject;
        colors[4 * pixel + channel] = value;
        colors[4 * pixel + 3] = 1;
        return value;
      });
      const {view} = builder.upload(id, 'float32', samples);
      return {id, format: 'float32', storage: {kind: 'buffer', values: view}} as const;
    };
    const image = [band('red', 0), band('green', 1), band('blue', 2)] as const;
    const depth = builder.allocate('depth', 'float32', pixelCount);
    const confidence = builder.allocate('confidence', 'float32', pixelCount);
    const intrinsics = builder.allocate('intrinsics', 'float32', viewCount * 9);
    builder.graph.add(
      new GPUImageMultiviewDepth({
        device: builder.device,
        grid: {width, height: HEIGHT},
        viewCount,
        image,
        weights: {buffers: uploadIllustrativeWeights(builder)},
        output: {
          depth: depth.view,
          confidence: confidence.view,
          extrinsics: builder.allocate('extrinsics', 'float32', viewCount * 12).view,
          intrinsics: intrinsics.view,
          status: {complete: builder.allocate('complete', 'uint32', 1).view}
        }
      })
    );
    return {
      outputs: {
        raster: {columns: width, rows: HEIGHT * viewCount},
        colors: builder.upload('rgb', 'float32x4', colors),
        depth,
        confidence,
        intrinsics
      }
    };
  },
  interaction: {
    kind: 'probe',
    hint: 'probe view depth',
    rest: [0.5, 0.5],
    resolve(pointer, {world, outputs, peek}) {
      const {raster} = outputs;
      const {index} = getPixelAt(raster, world, pointer.x, pointer.y);
      const viewIndex = Math.floor(index / (raster.columns * HEIGHT));
      const depth = peek(outputs.depth)?.[index];
      const confidence = peek(outputs.confidence)?.[index];
      const focalLength = peek(outputs.intrinsics)?.[viewIndex * 9];
      const viewLabel = `View ${viewIndex + 1}`;
      return {
        glyphs: [getPixelBox(raster, world, index)],
        readout:
          depth === undefined
            ? `${viewLabel} · relative Z`
            : Number.isFinite(depth)
              ? `${viewLabel} · Z ${depth.toFixed(3)} · conf ${confidence?.toFixed(2) ?? '…'} · fx ${focalLength?.toFixed(1) ?? '…'} px`
              : `${viewLabel} · invalid depth`
      };
    }
  },
  draw: ({outputs}) => [
    {layer: 'image', context: true, colors: outputs.colors, ...outputs.raster},
    {layer: 'raster', values: outputs.depth, ...outputs.raster, ramp: 'sequential'}
  ]
});
