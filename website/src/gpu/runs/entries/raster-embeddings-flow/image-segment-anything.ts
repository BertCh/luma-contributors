// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getMobileSAMOutputSizes,
  GPUImageSegmentAnything,
  prepareMobileSAMWeights,
  type MobileSAMConfiguration
} from '@luma-contributors/analysis/raster-analysis';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {createStorageBuffer, importBufferView} from '../../../demos/kit';
import {defineOperationRun, type RunBuffer, type RunFormat} from '../../define-run';
import {getRasterCell, getRasterCellCenter} from '../../pick';
import layout from './_lib/mobile-sam-synthetic-layout.json';
import {parameters} from './image-segment-anything.parameters';

const GRID = {width: 19, height: 11};
const RASTER = {columns: GRID.width, rows: GRID.height};
const PIXEL_COUNT = GRID.width * GRID.height;
const INITIAL_PROMPT = [8, 4] as const;
const REST = [
  (INITIAL_PROMPT[0] + 0.5) / GRID.width,
  (INITIAL_PROMPT[1] + 0.5) / GRID.height
] as const;

// The layout holds only tensor shapes and offsets from the small synthetic GPU fixture.
function createIllustrativeWeights(configuration: MobileSAMConfiguration) {
  const values = new Float32Array(layout.elementCount);
  for (const [name, {offset, shape}] of Object.entries(layout.tensors)) {
    const length = shape.reduce((product, axis) => product * axis, 1);
    const baseline = Number(
      name.endsWith('.running_var') ||
        (name.includes('.norm') && name.endsWith('.weight')) ||
        /(?:neck\.[13]|upscaling\.1)\.weight$/.test(name)
    );
    // Amplify the prompt signal so moving or relabelling the point changes the rendered logits.
    let gain = 1;
    if (name.startsWith('prompt_encoder.point_embeddings.')) gain = 8;
    if (name.endsWith('positional_encoding_gaussian_matrix')) gain = 3;
    if (name.startsWith('mask_decoder.transformer.') && name.endsWith('_proj.weight')) gain = 2;
    let state = 2166136261;
    for (const character of name) state = Math.imul(state ^ character.charCodeAt(0), 16777619);
    for (let index = 0; index < length; index++) {
      state ^= state << 13;
      state ^= state >>> 17;
      state ^= state << 5;
      values[offset + index] = baseline + (gain * ((state >>> 24) - 128)) / 512;
    }
  }
  return prepareMobileSAMWeights(values, layout, configuration);
}

export default defineOperationRun({
  parameters,
  rebuildOn: ['configuration.imageSize'],
  caption: 'Mask logits on synthetic RGB with illustrative weights.',
  createInputs() {
    const colors = new Float32Array(PIXEL_COUNT * 4);
    const channels = [0, 1, 2].map(channel =>
      Float32Array.from({length: PIXEL_COUNT}, (_, pixel) => {
        const column = pixel % GRID.width;
        const row = Math.floor(pixel / GRID.width);
        const sample = (17 * column + 11 * row + 53 * channel + column * row) % 251;
        colors[4 * pixel + channel] = (sample / 255) ** 2.2;
        colors[4 * pixel + 3] = 1;
        return sample;
      })
    );
    return {channels, colors, prompt: Float32Array.of(...INITIAL_PROMPT)};
  },
  build(builder, inputs, values) {
    const configuration: MobileSAMConfiguration = {
      imageSize: values['configuration.imageSize'],
      stages: [
        {channels: 4, depth: 1, heads: 1, window: 1},
        {channels: 8, depth: 1, heads: 2, window: 3},
        {channels: 8, depth: 1, heads: 2, window: 3},
        {channels: 12, depth: 1, heads: 2, window: 2}
      ],
      embeddingChannels: 16,
      decoderHeads: 2,
      decoderDepth: 2,
      decoderFeedForwardChannels: 24
    };
    const {device} = builder;
    const common = {grid: GRID, device, configuration};
    const groups = Object.entries(createIllustrativeWeights(configuration));
    const isEncoderGroup = (name: string) => name.startsWith('image_encoder.');
    const sizes = getMobileSAMOutputSizes(GRID, 1, false, false, configuration);
    const embedding = builder.allocate('embedding', 'float32', sizes.embedding);
    const encoderComplete = builder.allocate('encoder-complete', 'uint32', 1);
    const encoderGraph = new GPUCommandGraph<void>(device, {id: 'mobile-sam-encode'});
    const borrowForEncoder = <Format extends RunFormat>(buffer: RunBuffer<Format>) =>
      importBufferView(encoderGraph, buffer.id, buffer.buffer, buffer.format, buffer.length);
    const uploadEncoder = (id: string, data: Float32Array) =>
      importBufferView(
        encoderGraph,
        id,
        builder.own(createStorageBuffer(device, data)),
        'float32',
        data.length
      );
    const band = (id: string, channel: number) =>
      ({
        id,
        format: 'float32',
        storage: {
          kind: 'buffer',
          values: uploadEncoder(id, inputs.channels[channel])
        }
      }) as const;
    encoderGraph.add(
      new GPUImageSegmentAnything({
        ...common,
        stage: 'encode',
        weights: Object.fromEntries(
          groups
            .filter(([name]) => isEncoderGroup(name))
            .map(([name, data]) => [name, uploadEncoder(name, data)])
        ),
        image: [band('red', 0), band('green', 1), band('blue', 2)],
        output: {
          embedding: borrowForEncoder(embedding),
          status: {complete: borrowForEncoder(encoderComplete)}
        }
      })
    );
    const compiledEncoder = builder.own(encoderGraph.compile());
    let hasEncoded = false;
    const coordinates = builder.allocate('coordinates', 'float32', 2);
    const labels = builder.allocate('labels', 'uint32', 1);
    const maskLogits = builder.allocate('mask-logits', 'float32', sizes.maskLogits);
    builder.graph.add(
      new GPUImageSegmentAnything({
        ...common,
        stage: 'decode',
        weights: Object.fromEntries(
          groups
            .filter(([name]) => !isEncoderGroup(name))
            .map(([name, data]) => [name, builder.upload(name, 'float32', data).view])
        ),
        embedding: embedding.view,
        inputStatus: {complete: encoderComplete.view},
        points: {count: 1, coordinates: coordinates.view, labels: labels.view},
        output: {
          maskLogits: maskLogits.view,
          lowResolutionLogits: builder.allocate(
            'native-logits',
            'float32',
            sizes.lowResolutionLogits
          ).view,
          iou: builder.allocate('iou', 'float32', sizes.iou).view,
          status: {complete: builder.allocate('decoder-complete', 'uint32', 1).view}
        }
      })
    );
    return {
      outputs: {maskLogits, colors: builder.upload('rgb', 'float32x4', inputs.colors)},
      update(current) {
        // The first decoder submission is queued after this build's one encoder submission.
        if (!hasEncoded) {
          const encoder = device.createCommandEncoder({id: 'mobile-sam-encode-commands'});
          try {
            compiledEncoder.encode(encoder, {parameters: undefined});
            device.submit(encoder.finish());
            hasEncoded = true;
          } finally {
            encoder.destroy();
          }
        }
        coordinates.write(inputs.prompt);
        labels.write(Uint32Array.of(current['points.labels']));
      }
    };
  },
  interaction: {
    kind: 'place',
    hint: 'move point prompt',
    rest: REST,
    resolve(pointer, {inputs, world}) {
      const bounds = [0, 0, world.width, world.height] as const;
      const {column, row} = getRasterCell(GRID.width, GRID.height, bounds, pointer.x, pointer.y);
      const rerun = column !== inputs.prompt[0] || row !== inputs.prompt[1];
      inputs.prompt.set([column, row]);
      return {
        rerun,
        glyphs: [
          {
            shape: 'crosshair',
            at: getRasterCellCenter(GRID.width, GRID.height, bounds, column, row)
          }
        ],
        readout: `points.coordinates (${column}, ${row})`
      };
    }
  },
  draw: ({outputs}) => [
    {layer: 'image', context: true, colors: outputs.colors, ...RASTER},
    {
      layer: 'raster',
      values: outputs.maskLogits,
      ...RASTER,
      ramp: 'diverging',
      range: [-0.06, 0.06],
      smoothing: true,
      alpha: 0.8
    }
  ]
});
