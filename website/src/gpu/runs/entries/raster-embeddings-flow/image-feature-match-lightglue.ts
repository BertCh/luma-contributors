// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  ALIKED_DESCRIPTOR_DIMENSIONS,
  getGPUImageFeatureMatchLightGlueParameterValues,
  GPUImageFeatureMatchLightGlue,
  LIGHTGLUE_PARAMETER_COUNT,
  type GPUImageFeatureMatchLightGlueProps
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun, type RunBuffer} from '../../define-run';
import {bindAxes} from '../../interaction';
import {parameters} from './image-feature-match-lightglue.parameters';

const GRID = {width: 32, height: 32};
const SECOND_COLUMN = GRID.width + 6;
const DISPLAY_COLUMNS = SECOND_COLUMN + GRID.width;
const KEYPOINT_COUNT = 16;
// The slider ranges are tuned to this illustrative checkpoint.
const WEIGHT_SEED = 1;

// One packed ALIKED-n16 extractor, LightGlue input projection, transformer, and assignment head.
const WEIGHT_LENGTHS = {aliked: 676876, projection: 33088, layer: 1250817, assignment: 66049};

function createIllustrativeWeights() {
  let index = WEIGHT_SEED;
  function shard(length: number, scale: number) {
    return Float32Array.from({length}, () => {
      const word = index++;
      let mixed = Math.imul(word ^ (word >>> 16), 0x7feb352d);
      mixed = Math.imul(mixed ^ (mixed >>> 15), 0x846ca68b);
      return (((mixed ^ (mixed >>> 16)) & 65535) / 32768 - 1) * scale;
    });
  }
  return {
    aliked: shard(WEIGHT_LENGTHS.aliked, 0.1),
    projection: shard(WEIGHT_LENGTHS.projection, 0.15),
    layer: shard(WEIGHT_LENGTHS.layer, 0.08),
    assignment: shard(WEIGHT_LENGTHS.assignment, 0.15)
  };
}

// The synthetic homography pair from the GPU spec, reduced to a single encoder tile.
function createImages() {
  const first = Float32Array.from({length: GRID.width * GRID.height}, (_, index) => {
    const column = index % GRID.width;
    const row = Math.floor(index / GRID.width);
    const texture =
      Math.sin(column * 0.19 + row * 0.32) +
      Math.sin(column * 0.47 - row * 0.29) +
      Math.cos(column * row * 0.011);
    const tileColumn = Math.floor(column / 8);
    const tileRow = Math.floor(row / 7);
    const hashed = Math.imul(tileColumn + 15 * tileRow + 1, 0x45d9f3b) >>> 0;
    return 0.5 + 0.07 * texture + ((hashed >>> 22) / 1023 - 0.5) * 0.47;
  });
  const sample = (column: number, row: number) =>
    column >= 0 && column < GRID.width && row >= 0 && row < GRID.height
      ? first[row * GRID.width + column]
      : 0.5;
  const second = Float32Array.from(first, (_, index) => {
    const column = index % GRID.width;
    const row = Math.floor(index / GRID.width);
    const sourceColumn = (column - 4) / (1 - 0.00055 * column);
    const sourceRow = row * (1 + 0.00055 * sourceColumn) + 3;
    const left = Math.floor(sourceColumn);
    const top = Math.floor(sourceRow);
    const horizontal = sourceColumn - left;
    const vertical = sourceRow - top;
    return (
      (1 - vertical) * ((1 - horizontal) * sample(left, top) + horizontal * sample(left + 1, top)) +
      vertical * ((1 - horizontal) * sample(left, top + 1) + horizontal * sample(left + 1, top + 1))
    );
  });
  const display = new Float32Array(DISPLAY_COLUMNS * GRID.height).fill(NaN);
  for (let row = 0; row < GRID.height; row++) {
    const start = row * GRID.width;
    const end = start + GRID.width;
    display.set(first.subarray(start, end), row * DISPLAY_COLUMNS);
    display.set(second.subarray(start, end), row * DISPLAY_COLUMNS + SECOND_COLUMN);
  }
  return {first, second, display};
}

async function readRows<Values extends Float32Array | Uint32Array>(
  source: RunBuffer<'float32'> | RunBuffer<'uint32'>,
  TypedArray: new (buffer: ArrayBufferLike, byteOffset: number, length: number) => Values
) {
  const bytes = await source.buffer.readAsync();
  return new TypedArray(bytes.buffer, bytes.byteOffset, source.length);
}

export default defineOperationRun({
  parameters,
  caption:
    'Dots mark ALIKED keypoints and blue lines show LightGlue matches from illustrative weights.',
  createInputs: ({world}) => ({world, ...createImages()}),
  build(builder, inputs) {
    function image(id: string, samples: Float32Array): GPUImageFeatureMatchLightGlueProps['first'] {
      return {
        grid: GRID,
        bands: [
          {
            id,
            format: 'float32',
            storage: {kind: 'buffer', values: builder.upload(id, 'float32', samples).view}
          }
        ]
      };
    }
    const scalar = (id: string) => builder.allocate(id, 'uint32', 1);
    const counts = (id: string, count: RunBuffer<'uint32'>) => ({
      count: count.view,
      requiredCount: scalar(`${id}-required`).view,
      overflow: scalar(`${id}-overflow`).view
    });
    function features(id: string) {
      const coordinates = builder.allocate(`${id}-pixels`, 'float32', 2 * KEYPOINT_COUNT);
      const count = scalar(`${id}-count`);
      return {
        coordinates,
        count,
        views: {
          coordinates: coordinates.view,
          scores: builder.allocate(`${id}-scores`, 'float32', KEYPOINT_COUNT).view,
          descriptors: builder.allocate(
            `${id}-descriptors`,
            'float32',
            ALIKED_DESCRIPTOR_DIMENSIONS * KEYPOINT_COUNT
          ).view,
          validity: builder.allocate(`${id}-validity`, 'uint32', KEYPOINT_COUNT).view,
          status: counts(id, count)
        }
      };
    }
    const first = features('first');
    const second = features('second');
    const leftRows = builder.allocate('left-rows', 'uint32', KEYPOINT_COUNT);
    const rightRows = builder.allocate('right-rows', 'uint32', KEYPOINT_COUNT);
    const count = scalar('match-count');
    const thresholds = builder.allocate('thresholds', 'float32', LIGHTGLUE_PARAMETER_COUNT);
    const weights = createIllustrativeWeights();
    const uploadWeights = (name: keyof typeof weights) =>
      builder.upload(`weights-${name}`, 'float32', weights[name]).view;
    builder.graph.add(
      new GPUImageFeatureMatchLightGlue({
        first: image('first', inputs.first),
        second: image('second', inputs.second),
        keypointCount: KEYPOINT_COUNT,
        maximumIterations: 1,
        weights: {
          aliked: uploadWeights('aliked'),
          projection: uploadWeights('projection'),
          layers: [uploadWeights('layer')],
          assignment: uploadWeights('assignment')
        },
        parameters: thresholds.view,
        output: {
          first: first.views,
          second: second.views,
          matches: {
            leftRows: leftRows.view,
            rightRows: rightRows.view,
            scores: builder.allocate('match-confidence', 'float32', KEYPOINT_COUNT).view,
            status: {
              ...counts('matches', count),
              iterationCount: scalar('iteration-count').view,
              converged: scalar('converged').view,
              iterationLimitReached: scalar('iteration-limit-reached').view
            }
          }
        }
      })
    );
    return {
      outputs: {
        display: builder.upload('image-pair', 'float32', inputs.display),
        first,
        second,
        leftRows,
        rightRows,
        count
      },
      update: ({detectionThreshold, matchThreshold}) =>
        thresholds.write(
          getGPUImageFeatureMatchLightGlueParameterValues({
            detectionThreshold,
            matchThreshold,
            depthConfidence: 1,
            widthConfidence: 1
          })
        )
    };
  },
  async afterRun({inputs: {world}, outputs, upload}) {
    async function readPositions(side: typeof outputs.first, columnOffset: number) {
      const [[count], pixels] = await Promise.all([
        readRows(side.count, Uint32Array),
        readRows(side.coordinates, Float32Array)
      ]);
      return Array.from({length: count}, (_, row) => [
        ((pixels[2 * row] + columnOffset + 0.5) / DISPLAY_COLUMNS) * world.width,
        (1 - (pixels[2 * row + 1] + 0.5) / GRID.height) * world.height
      ]);
    }
    const [first, second, [count], leftRows, rightRows] = await Promise.all([
      readPositions(outputs.first, 0),
      readPositions(outputs.second, SECOND_COLUMN),
      readRows(outputs.count, Uint32Array),
      readRows(outputs.leftRows, Uint32Array),
      readRows(outputs.rightRows, Uint32Array)
    ]);
    const segments = new Float32Array(4 * count);
    for (let row = 0; row < count; row++) {
      segments.set(first[leftRows[row]], 4 * row);
      segments.set(second[rightRows[row]], 4 * row + 2);
    }
    return {
      points:
        first.length + second.length
          ? upload('keypoints', 'float32x2', Float32Array.from([...first, ...second].flat()))
          : null,
      segments: count ? upload('match-links', 'float32x4', segments) : null,
      endpoints: count ? upload('matched-keypoints', 'float32x2', segments) : null
    };
  },
  interaction: bindAxes(parameters, {
    kind: 'pad',
    hint: 'filter feature matches',
    x: 'detectionThreshold',
    y: 'matchThreshold',
    decorate: ({detectionThreshold, matchThreshold}, pointer) => ({
      glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}],
      readout: `Detection ${detectionThreshold.toFixed(5)} · match ${matchThreshold.toFixed(4)}`
    })
  }),
  draw: ({outputs, extra, theme}) => {
    const matchColor = [...theme.categories[0], 1] as const;
    return [
      {
        layer: 'raster',
        context: true,
        values: outputs.display,
        columns: DISPLAY_COLUMNS,
        rows: GRID.height,
        ramp: 'grey',
        range: [0, 1]
      },
      ...(extra?.points ? [{layer: 'dots' as const, positions: extra.points, radius: 9}] : []),
      ...(extra?.segments
        ? [{layer: 'lines' as const, segments: extra.segments, radius: 3.5, color: matchColor}]
        : []),
      ...(extra?.endpoints
        ? [{layer: 'dots' as const, positions: extra.endpoints, radius: 10, color: matchColor}]
        : [])
    ];
  }
});
