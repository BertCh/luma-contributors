// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUImageObjectDetectionParameterValues,
  getImageObjectDetectionWeightLayout,
  GPUImageObjectDetection,
  IMAGE_OBJECT_DETECTION_PARAMETER_LENGTH
} from '@luma-contributors/analysis/raster-analysis';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {defineOperationRun} from '../../define-run';
import {readFloat32, readUint32} from '../raster-bands-indices/support/labels';
import {parameters} from './image-object-detection.parameters';

const IMAGE_SIZE = 384;
const PATCH_SIZE = 16;
const PIXEL_COUNT = IMAGE_SIZE ** 2;
const RASTER = {columns: IMAGE_SIZE, rows: IMAGE_SIZE};
const CLASS_COUNT = 2;
const OBJECT_PATCHES = [
  [5, 4],
  [13, 5],
  [19, 8],
  [8, 11],
  [16, 14],
  [5, 17],
  [12, 19],
  [19, 19]
];

function createImage() {
  const red = new Float32Array(PIXEL_COUNT);
  const green = new Float32Array(PIXEL_COUNT);
  const blue = new Float32Array(PIXEL_COUNT);
  const colors = new Float32Array(4 * PIXEL_COUNT);
  for (let row = 0; row < IMAGE_SIZE; row++) {
    for (let column = 0; column < IMAGE_SIZE; column++) {
      const pixel = row * IMAGE_SIZE + column;
      const lane = Math.abs(row - (0.42 * column + 96)) < 10 || Math.abs(column - 171) < 7;
      const field = 0.04 * Math.sin(column / 27 + row / 48) + 0.02 * Math.cos(row / 8);
      red[pixel] = 0.13 + field + (lane ? 0.09 : 0);
      green[pixel] = 0.23 + field + (lane ? 0.07 : 0);
      blue[pixel] = 0.22 + field + (lane ? 0.07 : 0);
    }
  }
  for (const [rank, [patchColumn, patchRow]] of OBJECT_PATCHES.entries()) {
    const centerColumn = patchColumn * PATCH_SIZE + PATCH_SIZE / 2;
    const centerRow = patchRow * PATCH_SIZE + PATCH_SIZE / 2;
    for (let row = -8; row < 8; row++) {
      for (let column = -10; column < 10; column++) {
        const pixel = (centerRow + row) * IMAGE_SIZE + centerColumn + column;
        const edge = row === -8 || column === -10;
        red[pixel] = edge ? 0.38 : 0.93 - 0.045 * rank;
        green[pixel] = edge ? 0.39 : rank % 2 === 0 ? 0.66 : 0.55;
        blue[pixel] = edge ? 0.36 : rank % 2 === 0 ? 0.35 : 0.58;
      }
    }
  }
  for (let pixel = 0; pixel < PIXEL_COUNT; pixel++) {
    colors[4 * pixel] = red[pixel];
    colors[4 * pixel + 1] = green[pixel];
    colors[4 * pixel + 2] = blue[pixel];
    colors[4 * pixel + 3] = 1;
  }
  return {red, green, blue, colors};
}

function createIllustrativeWeights() {
  // Like the headless fixture, populate canonical float32 shards directly.
  // Sparse weights pass a centre-pixel red signal to the proposal head. Query lanes give
  // the strongest proposals distinct scores and alternating illustrative class columns.
  const layout = getImageObjectDetectionWeightLayout({model: 'nano', classCount: CLASS_COUNT});
  const shards = layout.bufferLengths.map(length => new Float32Array(length));
  const tensor = (name: string) => {
    const {buffer, offset, shape} = layout.tensors[name];
    return shards[buffer].subarray(offset, offset + shape.reduce((size, axis) => size * axis, 1));
  };
  for (const name of Object.keys(layout.tensors)) {
    if (/\.gamma$|\.norm\d?\.weight$|\.bn\.weight$|enc_output_norm\.0\.weight$/.test(name)) {
      tensor(name).fill(1);
    }
  }

  const redCenter = (PATCH_SIZE / 2) * (PATCH_SIZE + 1);
  const backboneWidth = layout.tensors['backbone.patch_embed.proj.weight'].shape[1];
  tensor('backbone.patch_embed.proj.weight')[redCenter * backboneWidth] = 0.3;
  tensor('backbone.patch_embed.proj.bias')[1] = 2;
  const queryFeatures = tensor('query_feat.weight');
  const hiddenWidth = layout.tensors['query_feat.weight'].shape[1];
  for (const name of ['projector.cv1', 'projector.cv2']) {
    tensor(`${name}.conv.weight`)[0] = 1;
    tensor(`${name}.bn.bias`).set([1, 3]);
  }
  const encoder = tensor('transformer.enc_output.0.weight');
  encoder[0] = 1;
  encoder[hiddenWidth + 1] = 1;
  tensor('transformer.enc_out_class_embed.0.weight')[0] = 1;
  tensor('class_embed.bias').fill(-2);
  const classWeights = tensor('class_embed.weight');
  for (let rank = 0; rank < OBJECT_PATCHES.length; rank++) {
    queryFeatures[rank * hiddenWidth + rank] = 1;
    classWeights[rank * CLASS_COUNT + (rank % CLASS_COUNT)] = (4.7 - 0.32 * rank) / 16;
  }
  tensor('bbox_embed.layers.2.bias').set([0, 0, Math.log(1.6), Math.log(1.4)]);
  return shards;
}

export default defineOperationRun({
  parameters,
  rebuildOn: ['outputCapacity'],
  caption: 'RF-DETR Nano on synthetic RGB with illustrative, hand-set weights.',
  createInputs({world}) {
    const grid: GPURasterMetadata = {
      width: IMAGE_SIZE,
      height: IMAGE_SIZE,
      affine: [world.width / IMAGE_SIZE, 0, 0, 0, -1 / IMAGE_SIZE, 1],
      pixelInterpretation: 'area'
    };
    return {...createImage(), grid};
  },
  build(builder, inputs, {outputCapacity}) {
    const band = (id: 'red' | 'green' | 'blue') =>
      ({
        id,
        format: 'float32',
        storage: {kind: 'buffer', values: builder.upload(id, 'float32', inputs[id]).view}
      }) as const;
    const frame = builder.allocate(
      'parameters',
      'float32',
      IMAGE_OBJECT_DETECTION_PARAMETER_LENGTH
    );
    const boxes = builder.allocate('boxes', 'float32x4', outputCapacity);
    const scores = builder.allocate('scores', 'float32', outputCapacity);
    const classIds = builder.allocate('class-ids', 'uint32', outputCapacity);
    const count = builder.allocate('count', 'uint32', 1);
    const requiredCount = builder.allocate('required-count', 'uint32', 1);
    builder.graph.add(
      new GPUImageObjectDetection({
        device: builder.device,
        grid: inputs.grid,
        model: 'nano',
        classCount: CLASS_COUNT,
        image: [band('red'), band('green'), band('blue')],
        weights: {
          buffers: createIllustrativeWeights().map(
            (shard, index) => builder.upload(`weight-shard-${index}`, 'float32', shard).view
          )
        },
        parameters: frame.view,
        output: {
          boxes: boxes.view,
          scores: scores.view,
          classIds: classIds.view,
          queryIds: builder.allocate('query-ids', 'uint32', outputCapacity).view,
          status: {
            count: count.view,
            requiredCount: requiredCount.view,
            overflow: builder.allocate('overflow', 'uint32', 1).view,
            complete: builder.allocate('complete', 'uint32', 1).view,
            invalidCount: builder.allocate('invalid-count', 'uint32', 1).view
          }
        }
      })
    );
    return {
      outputs: {
        boxes,
        scores,
        classIds,
        count,
        requiredCount,
        colors: builder.upload('rgb', 'float32x4', inputs.colors)
      },
      update: ({scoreThreshold}) =>
        frame.write(getGPUImageObjectDetectionParameterValues(inputs.grid, scoreThreshold))
    };
  },
  async afterRun({outputs, upload}) {
    const [boxes, classIds, [count]] = await Promise.all([
      readFloat32(outputs.boxes),
      readUint32(outputs.classIds),
      readUint32(outputs.count)
    ]);
    const segments: number[][] = [[], []];
    for (let row = 0; row < count; row++) {
      const [left, bottom, right, top] = boxes.subarray(4 * row, 4 * row + 4);
      segments[classIds[row]].push(
        left,
        bottom,
        right,
        bottom,
        right,
        bottom,
        right,
        top,
        right,
        top,
        left,
        top,
        left,
        top,
        left,
        bottom
      );
    }
    return segments.map((values, index) =>
      values.length
        ? upload(`class-${index}-outlines`, 'float32x4', Float32Array.from(values))
        : null
    );
  },
  interaction: {
    kind: 'probe',
    hint: 'inspect a detection',
    rest: [5.5 / 24, 4.5 / 24],
    resolve(pointer, {outputs, peek}) {
      const count = peek(outputs.count)?.[0];
      const requiredCount = peek(outputs.requiredCount)?.[0];
      const boxes = peek(outputs.boxes);
      const scores = peek(outputs.scores);
      const classes = peek(outputs.classIds);
      if (count === undefined || !boxes || !scores || !classes) {
        return {readout: 'Reading detections'};
      }
      for (let row = 0; row < count; row++) {
        const [left, bottom, right, top] = boxes.subarray(4 * row, 4 * row + 4);
        if (pointer.x >= left && pointer.x <= right && pointer.y >= bottom && pointer.y <= top) {
          return {
            glyphs: [{shape: 'box', minimum: [left, bottom], maximum: [right, top]}],
            readout: `Class ${classes[row]} · score ${scores[row].toFixed(2)}`
          };
        }
      }
      return {
        glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}],
        readout:
          requiredCount === undefined ? `${count} boxes` : `${count} of ${requiredCount} boxes`
      };
    }
  },
  draw: ({outputs, extra, theme}) => [
    {layer: 'image', context: true, colors: outputs.colors, ...RASTER},
    ...(extra ?? []).flatMap((segments, index) =>
      segments
        ? [
            {
              layer: 'lines' as const,
              segments,
              color: [...theme.categories[index], 1] as const,
              radius: 0.006
            }
          ]
        : []
    )
  ]
});
