// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  addPromptExtractionImageRecipe,
  addPromptExtractionRecipe,
  getGPUPromptExtractionParameterValues,
  getMobileSAMOutputSizes,
  prepareMobileSAMWeights,
  type GPUPromptExtractionOutput,
  type MobileSAMConfiguration
} from '@luma-contributors/analysis/raster-analysis';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {createStorageBuffer, importBufferView} from '../../../demos/kit';
import {defineOperationRun, type RunBuffer, type RunFormat} from '../../define-run';
import {getRasterCell} from '../../pick';
import layout from './_lib/mobile-sam-synthetic-layout.json';
import {parameters} from './prompt-extraction.parameters';

const GRID = {
  width: 19,
  height: 11,
  affine: [0, 2, 1e9, 4, 0, -1e9],
  pixelInterpretation: 'area'
} as const;
const RASTER = {columns: GRID.width, rows: GRID.height};
const CELL_COUNT = GRID.width * GRID.height;
const INITIAL_CELL = {column: 8, row: 4};
const NEGATIVE_CELL = {column: 2, row: 7};

function createIllustrativeWeights() {
  const configuration: MobileSAMConfiguration = {
    imageSize: 32,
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
  const values = new Float32Array(layout.elementCount);
  for (const [name, {offset, shape}] of Object.entries(layout.tensors)) {
    const length = shape.reduce((product, axis) => product * axis, 1);
    const baseline = Number(
      name.endsWith('.running_var') ||
        (name.includes('.norm') && name.endsWith('.weight')) ||
        /(?:neck\.[13]|upscaling\.1)\.weight$/.test(name)
    );
    // Match the MobileSAM preview's gains so prompt edits visibly move the mask boundary.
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
  return {
    configuration,
    groups: Object.entries(prepareMobileSAMWeights(values, layout, configuration))
  };
}

// The affine interchanges raster axes in the source CRS. The picture uses source row order.
function getSourcePosition(column: number, row: number): [number, number] {
  return [GRID.affine[2] + GRID.affine[1] * row, GRID.affine[5] + GRID.affine[3] * column];
}

function getBox({column, row}: typeof INITIAL_CELL) {
  return {
    left: Math.max(0, column - 6) + 0.5,
    top: Math.max(0, row - 3) + 0.5,
    right: Math.min(GRID.width - 1, column + 8) + 0.5,
    bottom: Math.min(GRID.height - 1, row + 5) + 0.5
  };
}

function getPromptWords(cell: typeof INITIAL_CELL, threshold: number, label: 0 | 1) {
  const {left, top, right, bottom} = getBox(cell);
  return getGPUPromptExtractionParameterValues(GRID, {
    points: [
      {coordinates: getSourcePosition(cell.column + 0.5, cell.row + 0.5), label},
      {
        coordinates: getSourcePosition(NEGATIVE_CELL.column + 0.5, NEGATIVE_CELL.row + 0.5),
        label: 0
      }
    ],
    box: [...getSourcePosition(left, top), ...getSourcePosition(right, bottom)],
    threshold
  });
}

export default defineOperationRun({
  parameters,
  caption: 'Move the box and point over synthetic RGB with illustrative weights.',
  createInputs({aspect}) {
    const colors = new Float32Array(CELL_COUNT * 4);
    const channels = [0, 1, 2].map(channel =>
      Float32Array.from({length: CELL_COUNT}, (_, pixel) => {
        const column = pixel % GRID.width;
        const row = Math.floor(pixel / GRID.width);
        const sample = (17 * column + 11 * row + 53 * channel + column * row) % 251;
        colors[4 * pixel + channel] = (sample / 255) ** 2.2;
        colors[4 * pixel + 3] = 1;
        return sample;
      })
    );
    return {aspect, channels, colors, cell: INITIAL_CELL};
  },
  build(builder, inputs, values) {
    const {device} = builder;
    const {configuration, groups} = createIllustrativeWeights();
    const {embedding: embeddingLength} = getMobileSAMOutputSizes(
      GRID,
      0,
      false,
      false,
      configuration
    );
    const embedding = builder.allocate('embedding', 'float32', embeddingLength);
    const encodeComplete = builder.allocate('encode-complete', 'uint32', 1);
    const encoderGraph = new GPUCommandGraph<void>(device, {id: 'prompt-extraction-encode'});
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
        storage: {kind: 'buffer', values: uploadEncoder(id, inputs.channels[channel])}
      }) as const;
    const isEncoderGroup = (name: string) => name.startsWith('image_encoder.');
    const {cache} = addPromptExtractionImageRecipe(encoderGraph, {
      grid: GRID,
      configuration,
      image: [band('red', 0), band('green', 1), band('blue', 2)],
      weights: Object.fromEntries(
        groups
          .filter(([name]) => isEncoderGroup(name))
          .map(([name, data]) => [name, uploadEncoder(name, data)])
      ),
      output: {
        embedding: borrowForEncoder(embedding),
        status: {complete: borrowForEncoder(encodeComplete)}
      }
    }).outputs;
    const compiledEncoder = builder.own(encoderGraph.compile());
    let hasEncoded = false;

    const promptWords = (current: typeof values) =>
      getPromptWords(inputs.cell, current.threshold, current['points.label'] === 1 ? 1 : 0);
    const prompt = builder.upload('prompt-words', 'uint32', promptWords(values));
    const mask = builder.allocate('mask', 'uint32', CELL_COUNT);
    const positions = builder.allocate('polygon-positions', 'float32x2', 5 * CELL_COUNT);
    const ringOffsets = builder.allocate('ring-offsets', 'uint32', CELL_COUNT + 1);
    const ringCount = builder.allocate('ring-count', 'uint32', 1);
    const uintView = (id: string, length = 1) => builder.allocate(id, 'uint32', length).view;
    const output: GPUPromptExtractionOutput = {
      mask: {
        values: mask.view,
        validity: uintView('mask-validity', CELL_COUNT),
        status: {complete: uintView('mask-complete')}
      },
      polygons: {
        positions: positions.view,
        ringOffsets: ringOffsets.view,
        polygonOffsets: uintView('polygon-offsets', CELL_COUNT + 1),
        polygonClassValue: uintView('polygon-class', CELL_COUNT),
        polygonArea: builder.allocate('polygon-area', 'float32', CELL_COUNT).view,
        sourceFeatureRows: uintView('polygon-source-rows', CELL_COUNT),
        status: {
          count: uintView('polygon-count'),
          requiredCount: uintView('required-polygon-count'),
          ringCount: ringCount.view,
          requiredRingCount: uintView('required-ring-count'),
          vertexCount: uintView('vertex-count'),
          requiredVertexCount: uintView('required-vertex-count'),
          overflow: uintView('polygon-overflow'),
          complete: uintView('polygon-complete')
        }
      }
    };
    addPromptExtractionRecipe(builder.graph, {
      cache: {...cache, embedding: embedding.view, status: {complete: encodeComplete.view}},
      weights: Object.fromEntries(
        groups
          .filter(([name]) => !isEncoderGroup(name))
          .map(([name, data]) => [name, builder.upload(name, 'float32', data).view])
      ),
      pointCount: 2,
      hasBox: true,
      multimask: true,
      parameters: prompt.view,
      output
    });
    return {
      outputs: {
        mask,
        positions,
        ringOffsets,
        ringCount,
        colors: builder.upload('rgb', 'float32x4', inputs.colors)
      },
      update(current) {
        if (!hasEncoded) {
          const encoder = device.createCommandEncoder({id: 'prompt-extraction-encode-commands'});
          try {
            compiledEncoder.encode(encoder, {parameters: undefined});
            device.submit(encoder.finish());
            hasEncoded = true;
          } finally {
            encoder.destroy();
          }
        }
        prompt.write(promptWords(current));
      }
    };
  },
  async afterRun({inputs, outputs, upload}) {
    const [positionBytes, offsetBytes, countBytes] = await Promise.all([
      outputs.positions.buffer.readAsync(),
      outputs.ringOffsets.buffer.readAsync(),
      outputs.ringCount.buffer.readAsync()
    ]);
    const positions = new Float32Array(
      positionBytes.buffer,
      positionBytes.byteOffset,
      2 * outputs.positions.length
    );
    const offsets = new Uint32Array(
      offsetBytes.buffer,
      offsetBytes.byteOffset,
      outputs.ringOffsets.length
    );
    const [ringCount] = new Uint32Array(countBytes.buffer, countBytes.byteOffset, 1);
    const segments: number[] = [];
    // Rings are already closed. Convert the polygonizer's local XY into raster drawing units.
    for (let ring = 0; ring < ringCount; ring++) {
      for (let vertex = offsets[ring]; vertex + 1 < offsets[ring + 1]; vertex++) {
        for (const endpoint of [vertex, vertex + 1]) {
          segments.push(
            (positions[2 * endpoint + 1] / (GRID.affine[3] * GRID.width)) * inputs.aspect
          );
          segments.push(1 - positions[2 * endpoint] / (GRID.affine[1] * GRID.height));
        }
      }
    }
    return segments.length
      ? upload('polygon-outlines', 'float32x4', Float32Array.from(segments))
      : undefined;
  },
  interaction: {
    kind: 'window',
    hint: 'move prompt box',
    rest: [(INITIAL_CELL.column + 0.5) / GRID.width, (INITIAL_CELL.row + 0.5) / GRID.height],
    resolve(pointer, {inputs, values, world}) {
      const {column, row} = getRasterCell(
        GRID.width,
        GRID.height,
        [0, 0, world.width, world.height],
        pointer.x,
        pointer.y
      );
      const rerun = column !== inputs.cell.column || row !== inputs.cell.row;
      inputs.cell = {column, row};
      const {left, top, right, bottom} = getBox(inputs.cell);
      const display = (pixelColumn: number, pixelRow: number): [number, number] => [
        (pixelColumn / GRID.width) * world.width,
        (1 - pixelRow / GRID.height) * world.height
      ];
      return {
        rerun,
        glyphs: [
          {
            shape: 'box',
            minimum: display(left, bottom),
            maximum: display(right, top),
            dashed: true
          },
          {shape: 'crosshair', at: display(column + 0.5, row + 0.5)},
          {shape: 'dot', at: display(NEGATIVE_CELL.column + 0.5, NEGATIVE_CELL.row + 0.5)}
        ],
        readout: `${values['points.label'] === 1 ? 'Positive' : 'Negative'} point (${column}, ${row})`
      };
    }
  },
  draw: ({outputs, extra}) => [
    {layer: 'image', context: true, colors: outputs.colors, ...RASTER},
    {
      layer: 'raster',
      values: outputs.mask,
      ...RASTER,
      ramp: 'sequential',
      range: [0, 1],
      fade: true,
      alpha: 0.65
    },
    ...(extra ? [{layer: 'lines' as const, segments: extra}] : [])
  ]
});
