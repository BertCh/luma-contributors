// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getMonocularDepthWeightLayout,
  GPURasterMonocularDepth,
  type MonocularDepthModel,
  type MonocularDepthWeightLayout
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {getPixelAt, getPixelBox} from './_lib/embedding';
import {parameters} from './monocular-depth.parameters';

const HEIGHT = 26;
const MAXIMUM_SHARD_BYTES = 180_000;

// Match the synthetic GPU fixture. Seed each tensor independently so a block-count change
// preserves the weights of shared layers.
function createIllustrativeWeights(layout: MonocularDepthWeightLayout): Float32Array[] {
  const shards = layout.bufferLengths.map(length => new Float32Array(length));
  for (const [name, {shape, buffer, offset}] of Object.entries(layout.tensors)) {
    if (/layer[1-4]_rn\.bias$/.test(name)) continue;
    let state = 2166136261;
    for (const character of name) state = Math.imul(16777619, state ^ character.charCodeAt(0));
    const count = shape.reduce((product, axis) => product * axis, 1);
    const fanIn = shape.length === 2 ? shape[0] : count / shape[0];
    const scale = name.endsWith('.weight') && shape.length > 1 ? 1.35 / Math.sqrt(fanIn) : 0.2;
    const gain =
      name.includes('.norm') && name.endsWith('.weight')
        ? 1
        : name.endsWith('.gamma')
          ? 0.8
          : name.endsWith('.output_conv2.2.bias')
            ? 0.5
            : 0;
    for (let index = 0; index < count; index++) {
      state = Math.imul(1664525, state) + 1013904223;
      shards[buffer][offset + index] = gain + (((state >>> 8) / 2 ** 24) * 2 - 1) * scale;
    }
  }
  return shards;
}

export default defineOperationRun({
  parameters,
  rebuildOn: ['grid.width', 'model.blockCount'],
  caption: 'Relative inverse depth on synthetic RGB with illustrative weights.',
  createInputs: () => null,
  build(builder, _inputs, values) {
    const width = values['grid.width'];
    const model: MonocularDepthModel = {
      blockCount: values['model.blockCount'],
      embeddingWidth: 64,
      headCount: 2,
      positionGridSize: 3,
      reassemblyChannels: [4, 6, 8, 10],
      fusionChannels: 8,
      headChannels: 6
    };
    const pixelCount = width * HEIGHT;
    const colors = new Float32Array(pixelCount * 4);
    const band = (id: string, channel: number) => {
      const samples = Float32Array.from({length: pixelCount}, (_, pixel) => {
        const row = Math.floor(pixel / width);
        const column = pixel % width;
        const sample =
          ((pixel * 13 + row * 29 + column * 7 + 53 * channel + row * column * (channel + 1)) %
            251) /
          250;
        colors[4 * pixel + channel] = sample;
        colors[4 * pixel + 3] = 1;
        return sample;
      });
      const {view} = builder.upload(id, 'float32', samples);
      return {id, format: 'float32', storage: {kind: 'buffer', values: view}} as const;
    };
    const image = [band('red', 0), band('green', 1), band('blue', 2)] as const;
    const layout = getMonocularDepthWeightLayout(model, MAXIMUM_SHARD_BYTES);
    const buffers = createIllustrativeWeights(layout).map(
      (shard, index) => builder.upload(`weights-${index}`, 'float32', shard).view
    );
    const depth = builder.allocate('depth', 'float32', pixelCount);
    const complete = builder.allocate('complete', 'uint32', 1);
    builder.graph.add(
      new GPURasterMonocularDepth({
        device: builder.device,
        grid: {width, height: HEIGHT},
        model,
        image,
        weights: {buffers, maximumBufferBytes: MAXIMUM_SHARD_BYTES},
        output: {depth: depth.view, status: {complete: complete.view}}
      })
    );
    return {outputs: {depth, colors: builder.upload('rgb', 'float32x4', colors)}};
  },
  interaction: {
    kind: 'probe',
    hint: 'probe depth',
    rest: [0.5, 0.5],
    resolve(pointer, {world, outputs, peek}) {
      const raster = {columns: outputs.depth.length / HEIGHT, rows: HEIGHT};
      const {index} = getPixelAt(raster, world, pointer.x, pointer.y);
      const depth = peek(outputs.depth)?.[index];
      return {
        glyphs: [getPixelBox(raster, world, index)],
        readout:
          depth === undefined
            ? 'Relative inverse depth'
            : Number.isFinite(depth)
              ? `Inverse depth ${depth.toFixed(3)}`
              : 'Invalid depth'
      };
    }
  },
  draw: ({outputs}) => {
    const raster = {columns: outputs.depth.length / HEIGHT, rows: HEIGHT};
    return [
      {layer: 'image', context: true, colors: outputs.colors, ...raster},
      {layer: 'raster', values: outputs.depth, ...raster, ramp: 'sequential', smoothing: true}
    ];
  }
});
