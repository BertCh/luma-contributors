// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getDFineObjectDetectionHeadWeightLayout,
  getGPUImageObjectDetectionParameterValues,
  GPUDFineObjectDetectionHead,
  IMAGE_OBJECT_DETECTION_PARAMETER_LENGTH
} from '@luma-contributors/analysis/raster-analysis';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {defineOperationRun} from '../../define-run';
import {readFloat32, readUint32} from '../raster-bands-indices/support/labels';
import {parameters} from './dfine-object-detection-head.parameters';

const TILE_SIZE = 640;
const QUERY_COUNT = 300;
const HIDDEN_WIDTH = 128;
const CLASS_COUNT = 2;
const CORNER_WIDTH = 4 * 33;
const MAXIMUM_WEIGHT_BUFFER_BYTES = 80_000;
const QUERIES = [
  [0.23, 0.25, 0.25, 0.18, 8.3],
  [0.51, 0.29, 0.18, 0.24, 7.2],
  [0.89, 0.23, 0.24, 0.19, 6.5],
  [0.19, 0.54, 0.2, 0.17, 6],
  [0.53, 0.56, 0.25, 0.15, 5.45],
  [0.79, 0.49, 0.16, 0.2, 5],
  [0.26, 0.77, 0.23, 0.14, 4.5],
  [0.58, 0.83, 0.18, 0.17, 4.1],
  [0.82, 0.79, 0.21, 0.15, 3.6]
] as const;

function appendOutline(
  segments: number[],
  left: number,
  bottom: number,
  right: number,
  top: number
) {
  segments.push(left, bottom, right, bottom, right, bottom, right, top);
  segments.push(right, top, left, top, left, top, left, bottom);
}

function createIllustrativeWeights() {
  const layout = getDFineObjectDetectionHeadWeightLayout({
    model: 'nano',
    classCount: CLASS_COUNT,
    maximumBufferBytes: MAXIMUM_WEIGHT_BUFFER_BYTES
  });
  const shards = layout.bufferLengths.map(length => new Float32Array(length));
  const setWeight = (name: string, word: number, value: number) => {
    const {buffer, offset} = layout.tensors[name];
    shards[buffer][offset + word] = value;
  };

  // Like the headless fixture, route one feature through both hidden layers and put
  // distinct peaks in the corner distributions. These weights are hand-set for illustration.
  for (const head of ['pre_bbox_head', 'dec_bbox_head.0', 'dec_bbox_head.1', 'dec_bbox_head.2']) {
    setWeight(`${head}.layers.0.weight`, 0, 1);
    setWeight(`${head}.layers.1.weight`, 1, 1);
  }
  setWeight('pre_bbox_head.layers.0.bias', 0, -1);
  setWeight('pre_bbox_head.layers.2.weight', 4, 0.18);
  setWeight('dec_bbox_head.0.layers.2.weight', CORNER_WIDTH, Math.log(2));
  setWeight('dec_bbox_head.1.layers.2.weight', CORNER_WIDTH + 65, Math.log(2));
  setWeight('dec_bbox_head.2.layers.2.weight', CORNER_WIDTH + 98, Math.log(2));
  setWeight('dec_bbox_head.2.layers.2.bias', 130, Math.log(2));
  for (let classId = 0; classId < CLASS_COUNT; classId++) {
    const scoreChannel = HIDDEN_WIDTH - CLASS_COUNT + classId;
    setWeight('dec_score_head.2.weight', scoreChannel * CLASS_COUNT + classId, 1);
    setWeight('dec_score_head.2.bias', classId, -5);
  }
  const quality = 'decoder.lqe_layers.2.reg_conf';
  setWeight(`${quality}.layers.0.weight`, 0, 1);
  setWeight(`${quality}.layers.1.weight`, 0, 1);
  return shards;
}

export default defineOperationRun({
  parameters,
  rebuildOn: ['outputCapacity'],
  caption: 'D-FINE Nano with synthetic decoder tensors and illustrative, hand-set weights.',
  createInputs({world}) {
    const grid: GPURasterMetadata = {
      width: TILE_SIZE,
      height: TILE_SIZE,
      affine: [world.width / TILE_SIZE, 0, 0, 0, -1 / TILE_SIZE, 1],
      pixelInterpretation: 'area'
    };
    const decoderQueries = Array.from(
      {length: 3},
      () => new Float32Array(QUERY_COUNT * HIDDEN_WIDTH)
    );
    const references = new Float32Array(QUERY_COUNT * 4);
    const outlines: number[] = [];
    for (let queryId = 0; queryId < QUERY_COUNT; queryId++) {
      references.set([0.5, 0.5, 0.2, 0.2], queryId * 4);
    }
    for (const [queryId, [centerX, centerY, width, height, scoreSignal]] of QUERIES.entries()) {
      references.set([centerX, centerY, width, height], queryId * 4);
      const queryOffset = queryId * HIDDEN_WIDTH;
      decoderQueries[0][queryOffset] = 1.5 + (queryId % 3) * 0.75;
      decoderQueries[1][queryOffset] = 0.75;
      decoderQueries[2][queryOffset] = 1.25;
      decoderQueries[2][queryOffset + HIDDEN_WIDTH - CLASS_COUNT + (queryId % CLASS_COUNT)] =
        scoreSignal;
      appendOutline(
        outlines,
        (centerX - width / 2) * world.width,
        1 - centerY - height / 2,
        Math.min(1, centerX + width / 2) * world.width,
        1 - centerY + height / 2
      );
    }
    return {grid, decoderQueries, references, outlines: Float32Array.from(outlines)};
  },
  build(builder, inputs, {outputCapacity}) {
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
      new GPUDFineObjectDetectionHead({
        device: builder.device,
        model: 'nano',
        grid: inputs.grid,
        classCount: CLASS_COUNT,
        decoderQueries: inputs.decoderQueries.map(
          (queries, layerIndex) =>
            builder.upload(`decoder-queries-${layerIndex}`, 'float32', queries).view
        ),
        referenceBoxes: builder.upload('references', 'float32', inputs.references).view,
        weights: {
          buffers: createIllustrativeWeights().map(
            (shard, index) => builder.upload(`weight-shard-${index}`, 'float32', shard).view
          ),
          maximumBufferBytes: MAXIMUM_WEIGHT_BUFFER_BYTES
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
            invalidCount: builder.allocate('invalid-count', 'uint32', 1).view,
            complete: builder.allocate('complete', 'uint32', 1).view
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
        references: builder.upload('reference-outlines', 'float32x4', inputs.outlines)
      },
      update: ({scoreThreshold}) =>
        frame.write(getGPUImageObjectDetectionParameterValues(inputs.grid, scoreThreshold))
    };
  },
  async afterRun({outputs, upload}) {
    const [boxes, classes, [count]] = await Promise.all([
      readFloat32(outputs.boxes),
      readUint32(outputs.classIds),
      readUint32(outputs.count)
    ]);
    const outlines = Array.from({length: CLASS_COUNT}, (): number[] => []);
    for (let row = 0; row < count; row++) {
      const [left, bottom, right, top] = boxes.subarray(4 * row, 4 * row + 4);
      appendOutline(outlines[classes[row]], left, bottom, right, top);
    }
    return outlines.map((segments, classId) =>
      segments.length
        ? upload(`class-${classId}-outlines`, 'float32x4', Float32Array.from(segments))
        : null
    );
  },
  interaction: {
    kind: 'probe',
    hint: 'inspect a box',
    rest: [0.23, 0.25],
    resolve(pointer, {outputs, peek}) {
      const count = peek(outputs.count)?.[0];
      const requiredCount = peek(outputs.requiredCount)?.[0];
      const boxes = peek(outputs.boxes);
      const scores = peek(outputs.scores);
      const classes = peek(outputs.classIds);
      if (count === undefined || requiredCount === undefined || !boxes || !scores || !classes) {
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
        readout: `${count} of ${requiredCount} boxes`
      };
    }
  },
  draw: ({outputs, extra, theme}) => [
    {layer: 'lines', context: true, segments: outputs.references, radius: 0.003},
    ...(extra ?? []).flatMap((segments, classId) =>
      segments
        ? [
            {
              layer: 'lines' as const,
              segments,
              color: [...theme.categories[classId], 1] as const,
              radius: 0.005
            }
          ]
        : []
    )
  ]
});
