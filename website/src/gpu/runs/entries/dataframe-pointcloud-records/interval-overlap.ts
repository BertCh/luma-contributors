// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getInt64TimeWords,
  GPUIntervalOverlapJoin
} from '@luma-contributors/analysis/dataframe-analysis';
import {defineOperationRun} from '../../define-run';
import {bindAxes} from '../../interaction';
import {parameters} from './interval-overlap.parameters';

// Like the headless fixture, these unsorted intervals include touching and nested endpoints
// near an epoch where adjacent ticks can round to the same JavaScript number.
const EPOCH = 1n << 53n;
const LEFT_INTERVALS = [
  [5, 10],
  [0, 4],
  [9, 13],
  [2, 8],
  [13, 16]
];
const RIGHT_INTERVALS = [
  [4, 7],
  [1, 3],
  [7, 11],
  [11, 13],
  [14, 17]
];
const MASK_LABELS = ['even', 'all', 'odd'];

function getTimelineSegments(intervals: number[][], top: number, width: number): Float32Array {
  const position = (tick: number) => (0.08 + (0.84 * tick) / 17) * width;
  return Float32Array.from(
    intervals.flatMap(([start, end], row) => {
      const height = top - 0.066 * row;
      return [position(start), height, position(end), height];
    })
  );
}

function getMask(rowCount: number, mode: number): Uint32Array {
  const keepParity = mode === 0 ? 0 : 1;
  return Uint32Array.from({length: rowCount}, (_, row) =>
    Number(mode === 1 || row % 2 === keepParity)
  );
}

export default defineOperationRun({
  parameters,
  createInputs: ({world}) => ({
    leftSegments: getTimelineSegments(LEFT_INTERVALS, 0.91, world.width),
    rightSegments: getTimelineSegments(RIGHT_INTERVALS, 0.38, world.width)
  }),
  build(builder, inputs) {
    const uploadEndpoints = (name: string, intervals: number[][], endpoint: number) =>
      builder.upload(
        name,
        'uint32x2',
        getInt64TimeWords(
          BigInt64Array.from(intervals, interval => EPOCH + BigInt(interval[endpoint]))
        )
      ).view;
    const leftMask = builder.allocate('left-mask', 'uint32', LEFT_INTERVALS.length);
    const rightMask = builder.allocate('right-mask', 'uint32', RIGHT_INTERVALS.length);
    const capacity = LEFT_INTERVALS.length * RIGHT_INTERVALS.length;
    const leftRows = builder.allocate('left-rows', 'uint32', capacity);
    const rightRows = builder.allocate('right-rows', 'uint32', capacity);
    const count = builder.allocate('count', 'uint32', 1);
    const statusView = (name: string) => builder.allocate(name, 'uint32', 1).view;
    builder.graph.add(
      new GPUIntervalOverlapJoin({
        leftStarts: uploadEndpoints('left-starts', LEFT_INTERVALS, 0),
        leftEnds: uploadEndpoints('left-ends', LEFT_INTERVALS, 1),
        rightStarts: uploadEndpoints('right-starts', RIGHT_INTERVALS, 0),
        rightEnds: uploadEndpoints('right-ends', RIGHT_INTERVALS, 1),
        leftMask: leftMask.view,
        rightMask: rightMask.view,
        output: {
          leftRows: leftRows.view,
          rightRows: rightRows.view,
          status: {
            count: count.view,
            requiredCount: statusView('required-count'),
            overflow: statusView('overflow'),
            complete: statusView('complete'),
            maskedCount: statusView('masked-count'),
            emptyCount: statusView('empty-count'),
            invalidCount: statusView('invalid-count')
          }
        }
      })
    );
    return {
      outputs: {
        count,
        leftRows,
        rightRows,
        leftSegments: builder.upload('left-segments', 'float32x4', inputs.leftSegments),
        rightSegments: builder.upload('right-segments', 'float32x4', inputs.rightSegments)
      },
      update(values) {
        leftMask.write(getMask(LEFT_INTERVALS.length, values.leftMask));
        rightMask.write(getMask(RIGHT_INTERVALS.length, values.rightMask));
      }
    };
  },
  async afterRun({inputs, outputs, read, upload}) {
    const [countBytes, leftBytes, rightBytes] = await Promise.all([
      read(outputs.count),
      read(outputs.leftRows),
      read(outputs.rightRows)
    ]);
    const [count] = new Uint32Array(countBytes.buffer, countBytes.byteOffset, 1);
    const leftRows = new Uint32Array(leftBytes.buffer, leftBytes.byteOffset, count);
    const rightRows = new Uint32Array(rightBytes.buffer, rightBytes.byteOffset, count);
    const links = new Float32Array(4 * count);
    for (let pair = 0; pair < count; pair++) {
      const left = 4 * leftRows[pair];
      const right = 4 * rightRows[pair];
      const start = Math.max(inputs.leftSegments[left], inputs.rightSegments[right]);
      const end = Math.min(inputs.leftSegments[left + 2], inputs.rightSegments[right + 2]);
      const middle = (start + end) / 2;
      links.set(
        [middle, inputs.leftSegments[left + 1], middle, inputs.rightSegments[right + 1]],
        4 * pair
      );
    }
    return count ? upload('overlap-links', 'float32x4', links) : null;
  },
  interaction: bindAxes(parameters, {
    kind: 'pad',
    hint: 'filter interval rows',
    x: 'leftMask',
    y: 'rightMask',
    decorate: (values, pointer) => ({
      glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}],
      readout: `leftMask ${MASK_LABELS[values.leftMask]} · rightMask ${MASK_LABELS[values.rightMask]}`
    })
  }),
  draw: ({outputs, extra}) => [
    {layer: 'lines', context: true, segments: outputs.leftSegments, radius: 2.5},
    {layer: 'lines', context: true, segments: outputs.rightSegments, radius: 2.5},
    ...(extra ? [{layer: 'lines' as const, segments: extra, radius: 1.6}] : [])
  ]
});
