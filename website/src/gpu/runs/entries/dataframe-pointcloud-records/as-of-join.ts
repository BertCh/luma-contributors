// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUAsOfJoin,
  getGPUAsOfJoinParameterValues
} from '@luma-contributors/analysis/dataframe-analysis';
import {defineOperationRun} from '../../define-run';
import {bindAxes} from '../../interaction';
import {parameters} from './as-of-join.parameters';

const LEFT_TIMES = new Float32Array([
  0, 2, 3, 5, 6, 8, 9, 11, 12, 14, 15, 16, 1, 2, 4, 6, 7, 8, 10, 11, 13, 14, 16, 6, 11, 16
]);
const LEFT_GROUPS = new Uint32Array([
  0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2
]);
// Interleaved groups with duplicate times. Group 2 has no right rows.
const RIGHT_TIMES = new Float32Array([0, 1, 2, 2, 4, 5, 7, 7, 9, 10, 12, 14, 15]);
const RIGHT_GROUPS = new Uint32Array([0, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0]);
const RIGHT_MASKS = [
  new Uint32Array(RIGHT_TIMES.length).fill(1),
  Uint32Array.from(RIGHT_TIMES, (_, row) => Number(row !== 3 && row !== 7)),
  Uint32Array.from(RIGHT_TIMES, (_, row) => Number(row % 2 === 0))
];

function getTimePosition(time: number, width: number): number {
  return (0.09 + (0.82 * time) / 16) * width;
}

export default defineOperationRun({
  parameters,
  createInputs({world}) {
    const leftPositions = new Float32Array(2 * LEFT_TIMES.length);
    const rightPositions = new Float32Array(2 * RIGHT_TIMES.length);
    LEFT_TIMES.forEach((time, row) => {
      leftPositions.set(
        [getTimePosition(time, world.width), 0.7 - 0.26 * LEFT_GROUPS[row]],
        2 * row
      );
    });
    RIGHT_TIMES.forEach((time, row) => {
      const duplicateOffset = time === RIGHT_TIMES[row - 1] ? 0.06 : 0;
      rightPositions.set(
        [getTimePosition(time, world.width), 0.84 - 0.26 * RIGHT_GROUPS[row] + duplicateOffset],
        2 * row
      );
    });
    return {leftPositions, rightPositions};
  },
  build(builder, inputs) {
    const rightMask = builder.allocate('right-mask', 'uint32', RIGHT_TIMES.length);
    const tolerance = builder.allocate('tolerance', 'float32', 1);
    const rightRows = builder.allocate('right-rows', 'uint32', LEFT_TIMES.length);
    const validity = builder.allocate('validity', 'uint32', LEFT_TIMES.length);
    builder.graph.add(
      new GPUAsOfJoin({
        leftTimestamps: builder.upload('left-times', 'float32', LEFT_TIMES).view,
        rightTimestamps: builder.upload('right-times', 'float32', RIGHT_TIMES).view,
        leftGroupIds: builder.upload('left-groups', 'uint32', LEFT_GROUPS).view,
        rightGroupIds: builder.upload('right-groups', 'uint32', RIGHT_GROUPS).view,
        rightMask: rightMask.view,
        parameters: tolerance.view,
        output: {
          rightRows: rightRows.view,
          validity: validity.view,
          status: {count: builder.allocate('left-count', 'uint32', 1).view}
        }
      })
    );
    return {
      outputs: {
        leftPositions: builder.upload('left-positions', 'float32x2', inputs.leftPositions),
        rightPositions: builder.upload('right-positions', 'float32x2', inputs.rightPositions),
        rightRows,
        validity
      },
      update(values) {
        tolerance.write(getGPUAsOfJoinParameterValues(values.parameters));
        rightMask.write(RIGHT_MASKS[values.rightMask]);
      }
    };
  },
  async afterRun({inputs, outputs, read, upload}) {
    const bytes = await read(outputs.rightRows);
    const rightRows = new Uint32Array(bytes.buffer, bytes.byteOffset, LEFT_TIMES.length);
    const segments: number[] = [];
    rightRows.forEach((rightRow, leftRow) => {
      if (rightRow === 0xffffffff) return;
      segments.push(
        inputs.leftPositions[2 * leftRow],
        inputs.leftPositions[2 * leftRow + 1],
        inputs.rightPositions[2 * rightRow],
        inputs.rightPositions[2 * rightRow + 1]
      );
    });
    return segments.length ? upload('match-links', 'float32x4', new Float32Array(segments)) : null;
  },
  interaction: bindAxes(parameters, {
    kind: 'pad',
    hint: 'adjust tolerance and mask',
    x: 'parameters',
    y: 'rightMask',
    decorate: (values, pointer) => ({
      glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}],
      readout: `${values.parameters} ticks · ${parameters[1].options?.[values.rightMask]}`
    })
  }),
  draw: ({outputs, extra}) => [
    {layer: 'dots', context: true, positions: outputs.rightPositions, radius: 3.5},
    {layer: 'dots', context: true, positions: outputs.leftPositions, radius: 2.5},
    ...(extra ? [{layer: 'lines' as const, segments: extra, radius: 1.5}] : []),
    {
      layer: 'dots',
      positions: outputs.leftPositions,
      values: outputs.validity,
      range: [0, 1],
      ramp: 'sequential',
      fade: true,
      radius: 3
    }
  ]
});
