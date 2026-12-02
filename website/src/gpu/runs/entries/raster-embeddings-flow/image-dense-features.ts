// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getImageDenseFeaturesWeightLayout,
  GPUImageDenseFeatures,
  GPURasterEmbeddingProjection,
  type ImageDenseFeaturesWeightLayout
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {getPixelAt, getPixelBox} from './_lib/embedding';
import {parameters} from './image-dense-features.parameters';

// The rectangular rotary test model and RGB formula, with more patches for the preview.
const GRID = {width: 24, height: 16};
const IMAGE_RASTER = {columns: GRID.width, rows: GRID.height};
const PIXEL_COUNT = GRID.width * GRID.height;
const MODEL = {variant: 'dinov3', embeddingWidth: 16, headCount: 2, registerCount: 2} as const;

function createIllustrativeWeights(layout: ImageDenseFeaturesWeightLayout, seed: number) {
  const shards = layout.bufferLengths.map(length => new Float32Array(length));
  for (const [name, {buffer, offset, shape}] of Object.entries(layout.tensors)) {
    const length = shape.reduce((product, axis) => product * axis, 1);
    const matrix = name.endsWith('.weight') && shape.length === 2;
    const gain = name.endsWith('.gamma') || /norm[12]?\.weight$/.test(name);
    const [inputWidth, outputWidth] = shape;
    let state = 2166136261 ^ seed;
    for (const character of name) state = Math.imul(state ^ character.charCodeAt(0), 16777619);
    for (let sourceIndex = 0; sourceIndex < length; sourceIndex++) {
      state = (Math.imul(1664525, state) + 1013904223) >>> 0;
      const sample = (state >>> 8) / 8388608 - 1;
      const weight = gain
        ? 0.8 + 0.35 * sample
        : sample * (matrix ? 0.9 / Math.sqrt(inputWidth) : 0.32);
      const index = matrix
        ? (sourceIndex % inputWidth) * outputWidth + Math.floor(sourceIndex / inputWidth)
        : sourceIndex;
      shards[buffer][offset + index] = weight;
    }
  }
  return shards;
}

export default defineOperationRun({
  parameters,
  rebuildOn: ['model.patchSize', 'model.blockCount'],
  caption: 'First embedding channel on synthetic RGB with illustrative weights.',
  createInputs({seed}) {
    const colors = new Float32Array(4 * PIXEL_COUNT).fill(1);
    const channels = [0, 1, 2].map(channel =>
      Float32Array.from({length: PIXEL_COUNT}, (_, pixel) => {
        const row = Math.floor(pixel / GRID.width);
        const column = pixel % GRID.width;
        const value =
          ((17 * column + 31 * row + 47 * channel + (channel + 1) * row * column) % 251) / 250;
        colors[4 * pixel + channel] = value;
        return value;
      })
    );
    return {channels, colors, seed};
  },
  build(builder, {channels, colors, seed}, values) {
    const model = {
      ...MODEL,
      patchSize: values['model.patchSize'],
      blockCount: values['model.blockCount']
    };
    const patches = {columns: GRID.width / model.patchSize, rows: GRID.height / model.patchSize};
    const patchCount = patches.columns * patches.rows;
    const layout = getImageDenseFeaturesWeightLayout(model);
    const buffers = createIllustrativeWeights(layout, seed).map(
      (shard, index) => builder.upload(`weights-${index}`, 'float32', shard).view
    );
    const band = (id: string, channel: number) =>
      ({
        id,
        format: 'float32',
        storage: {kind: 'buffer', values: builder.upload(id, 'float32', channels[channel]).view}
      }) as const;
    const patchEmbeddings = builder.allocate(
      'patch-embeddings',
      'float32',
      patchCount * model.embeddingWidth
    );
    const patchValidity = builder.allocate('patch-validity', 'uint32', patchCount);
    const complete = builder.allocate('complete', 'uint32', 1);
    builder.graph.add(
      new GPUImageDenseFeatures({
        device: builder.device,
        grid: GRID,
        model,
        image: [band('red', 0), band('green', 1), band('blue', 2)],
        weights: {layout, buffers},
        output: {
          patchEmbeddings: patchEmbeddings.view,
          patchValidity: patchValidity.view,
          status: {complete: complete.view}
        }
      })
    );

    // Project onto the first coordinate so every slider setting uses the same display basis.
    const basis = new Float32Array(model.embeddingWidth);
    basis[0] = 1;
    const features = builder.allocate('first-channel', 'float32', patchCount);
    builder.graph.add(
      new GPURasterEmbeddingProjection({
        pixelCount: patchCount,
        dimensions: model.embeddingWidth,
        vectors: patchEmbeddings.view,
        mask: patchValidity.view,
        componentCount: 1,
        mean: builder.upload('zero-mean', 'float32', new Float32Array(model.embeddingWidth)).view,
        components: builder.upload('feature-axis', 'float32', basis).view,
        output: {projected: features.view}
      })
    );
    return {outputs: {patches, features, colors: builder.upload('rgb', 'float32x4', colors)}};
  },
  interaction: {
    kind: 'probe',
    hint: 'probe a patch',
    rest: [0.46, 0.42],
    resolve(pointer, {outputs, world, peek}) {
      const {index, row, column} = getPixelAt(outputs.patches, world, pointer.x, pointer.y);
      const feature = peek(outputs.features)?.[index];
      return {
        glyphs: [getPixelBox(outputs.patches, world, index)],
        readout:
          Number.isFinite(feature) && feature !== undefined
            ? `Channel 1: ${feature.toFixed(2)} · patch ${column}, ${row}`
            : `Patch ${column}, ${row}`
      };
    }
  },
  draw: ({outputs}) => [
    {layer: 'image', context: true, colors: outputs.colors, ...IMAGE_RASTER},
    {
      layer: 'raster',
      values: outputs.features,
      ...outputs.patches,
      ramp: 'diverging',
      range: [-2, 2]
    }
  ]
});
