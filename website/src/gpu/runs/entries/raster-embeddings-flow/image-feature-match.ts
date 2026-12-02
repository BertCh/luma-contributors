// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUImageFeatureMatchParameterValues,
  getXFeatWeightLayout,
  GPUImageFeatureMatch,
  XFEAT_DESCRIPTOR_DIMENSIONS,
  XFEAT_PARAMETER_COUNT,
  type GPUImageFeatureMatchImage,
  type GPUImageFeatureMatchKeypoints,
  type XFeatChannels,
  type XFeatWeightLayout
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {bindAxes} from '../../interaction';
import {parameters} from './image-feature-match.parameters';

const GRID = {width: 64, height: 64};
const SECOND_COLUMN = GRID.width + 6;
const DISPLAY_COLUMNS = SECOND_COLUMN + GRID.width;
const KEYPOINT_COUNT = 32;
const CHANNELS: XFeatChannels = {
  stem: 2,
  downsample: 3,
  residual: 4,
  pyramid: 5,
  deep: 6,
  keypoint: 7
};

function hashWord(word: number): number {
  let mixed = Math.imul(word ^ (word >>> 16), 0x7feb352d);
  mixed = Math.imul(mixed ^ (mixed >>> 15), 0x846ca68b);
  return (mixed ^ (mixed >>> 16)) >>> 0;
}

// Use the reduced GPU fixture's seeded weights and its translated texture pair.
function createIllustrativeWeights(layout: XFeatWeightLayout): Float32Array[] {
  let wordOffset = 0;
  const offsets = layout.shardLengths.map(length => {
    const start = wordOffset;
    wordOffset += length;
    return start;
  });
  const shards = layout.shardLengths.map(length => new Float32Array(length));
  for (const {shard, offset, shape} of Object.values(layout.layers)) {
    const [outputs, inputs, kernel] = shape;
    const fanIn = inputs * kernel ** 2;
    const kernelCount = outputs * fanIn;
    const kernelScale = 1.6 / Math.sqrt(fanIn);
    for (let index = 0; index < kernelCount + outputs; index++) {
      const random = (hashWord(offsets[shard] + offset + index) & 65535) / 32768 - 1;
      shards[shard][offset + index] = random * (index < kernelCount ? kernelScale : 0.2);
    }
  }
  return shards;
}

function createTexture(horizontal: number, vertical: number): Float32Array {
  return Float32Array.from({length: GRID.width * GRID.height}, (_, index) => {
    const column = (index % GRID.width) - horizontal;
    const row = Math.floor(index / GRID.width) - vertical;
    if (column < 0 || column >= GRID.width || row < 0 || row >= GRID.height) return 0.5;
    const fine = hashWord(column * 719 + row * 93251) & 255;
    const coarse = hashWord(Math.floor(column / 5) * 631 + Math.floor(row / 5) * 56807 + 47) & 255;
    return (fine + 3 * coarse + ((7 * column + 13 * row) & 127)) / 1152;
  });
}

export default defineOperationRun({
  parameters,
  caption: 'Mutual XFeat links on translated textures with illustrative weights.',
  createInputs: ({world}) => ({world, first: createTexture(0, 0), second: createTexture(8, -8)}),
  build(builder, inputs) {
    const image = (id: string, samples: Float32Array): GPUImageFeatureMatchImage => ({
      grid: GRID,
      bands: [
        {
          id,
          format: 'float32',
          storage: {kind: 'buffer', values: builder.upload(id, 'float32', samples).view}
        }
      ]
    });
    const display = new Float32Array(DISPLAY_COLUMNS * GRID.height).fill(NaN);
    for (let row = 0; row < GRID.height; row++) {
      const start = row * GRID.width;
      const end = start + GRID.width;
      display.set(inputs.first.subarray(start, end), row * DISPLAY_COLUMNS);
      display.set(inputs.second.subarray(start, end), row * DISPLAY_COLUMNS + SECOND_COLUMN);
    }
    const status = (id: string) => ({
      count: builder.allocate(`${id}-count`, 'uint32', 1),
      requiredCount: builder.allocate(`${id}-required`, 'uint32', 1).view,
      overflow: builder.allocate(`${id}-overflow`, 'uint32', 1).view
    });
    const features = (id: string) => {
      const coordinates = builder.allocate(`${id}-pixels`, 'float32', 2 * KEYPOINT_COUNT);
      const {count, ...counts} = status(id);
      const views: GPUImageFeatureMatchKeypoints = {
        coordinates: coordinates.view,
        scores: builder.allocate(`${id}-scores`, 'float32', KEYPOINT_COUNT).view,
        descriptors: builder.allocate(
          `${id}-descriptors`,
          'float32',
          XFEAT_DESCRIPTOR_DIMENSIONS * KEYPOINT_COUNT
        ).view,
        validity: builder.allocate(`${id}-validity`, 'uint32', KEYPOINT_COUNT).view,
        status: {...counts, count: count.view}
      };
      return {coordinates, views};
    };
    const first = features('first');
    const second = features('second');
    const leftRows = builder.allocate('left-rows', 'uint32', KEYPOINT_COUNT);
    const rightRows = builder.allocate('right-rows', 'uint32', KEYPOINT_COUNT);
    const {count, ...counts} = status('matches');
    const parameterBuffer = builder.allocate('thresholds', 'float32', XFEAT_PARAMETER_COUNT);
    const layout = getXFeatWeightLayout(CHANNELS);
    const shards = createIllustrativeWeights(layout).map(
      (values, index) => builder.upload(`weights-${index}`, 'float32', values).view
    );
    builder.graph.add(
      new GPUImageFeatureMatch({
        first: image('first', inputs.first),
        second: image('second', inputs.second),
        channels: CHANNELS,
        keypointCount: KEYPOINT_COUNT,
        weights: {shards, layout},
        parameters: parameterBuffer.view,
        output: {
          first: first.views,
          second: second.views,
          matches: {
            leftRows: leftRows.view,
            rightRows: rightRows.view,
            scores: builder.allocate('cosine', 'float32', KEYPOINT_COUNT).view,
            status: {...counts, count: count.view}
          }
        }
      })
    );
    return {
      outputs: {
        display: builder.upload('image-pair', 'float32', display),
        first: first.coordinates,
        second: second.coordinates,
        leftRows,
        rightRows,
        count
      },
      update: ({detectionThreshold, cosineThreshold}) =>
        parameterBuffer.write(
          getGPUImageFeatureMatchParameterValues({detectionThreshold, cosineThreshold})
        )
    };
  },
  async afterRun({inputs: {world}, outputs, upload}) {
    const [countBytes, leftBytes, rightBytes, firstBytes, secondBytes] = await Promise.all([
      outputs.count.buffer.readAsync(),
      outputs.leftRows.buffer.readAsync(),
      outputs.rightRows.buffer.readAsync(),
      outputs.first.buffer.readAsync(),
      outputs.second.buffer.readAsync()
    ]);
    const [count] = new Uint32Array(countBytes.buffer, countBytes.byteOffset, 1);
    if (count === 0) return null;
    const leftRows = new Uint32Array(leftBytes.buffer, leftBytes.byteOffset, count);
    const rightRows = new Uint32Array(rightBytes.buffer, rightBytes.byteOffset, count);
    const first = new Float32Array(firstBytes.buffer, firstBytes.byteOffset, 2 * KEYPOINT_COUNT);
    const second = new Float32Array(secondBytes.buffer, secondBytes.byteOffset, 2 * KEYPOINT_COUNT);
    const segments = new Float32Array(4 * count);
    for (let index = 0; index < count; index++) {
      const left = 2 * leftRows[index];
      const right = 2 * rightRows[index];
      segments[4 * index] = ((first[left] + 0.5) / DISPLAY_COLUMNS) * world.width;
      segments[4 * index + 1] = (1 - (first[left + 1] + 0.5) / GRID.height) * world.height;
      segments[4 * index + 2] =
        ((second[right] + SECOND_COLUMN + 0.5) / DISPLAY_COLUMNS) * world.width;
      segments[4 * index + 3] = (1 - (second[right + 1] + 0.5) / GRID.height) * world.height;
    }
    return upload('match-links', 'float32x4', segments);
  },
  interaction: bindAxes(parameters, {
    kind: 'pad',
    hint: 'filter feature matches',
    x: 'detectionThreshold',
    y: 'cosineThreshold',
    decorate: ({detectionThreshold, cosineThreshold}, pointer) => ({
      glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}],
      readout: `Detection ${detectionThreshold.toFixed(3)} · cosine ${cosineThreshold.toFixed(3)}`
    })
  }),
  draw: ({outputs, extra}) => [
    {
      layer: 'raster',
      context: true,
      values: outputs.display,
      columns: DISPLAY_COLUMNS,
      rows: GRID.height,
      ramp: 'grey',
      range: [0, 1]
    },
    ...(extra ? [{layer: 'lines' as const, segments: extra}] : [])
  ]
});
