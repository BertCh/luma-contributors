// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPUParameterBuffer,
  importGraphBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  getGPUAsOfJoinParameterValues,
  GPUAsOfJoin
} from '../../../src/dataframe-analysis/asof-join/index';
import {getInt64TimeWords} from '../../../src/dataframe-analysis/time-window-filter/time-words';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {
  createInputBuffer,
  createOutputBuffer,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {
  type AsOfJoinSide,
  FLOAT_BOUNDARY_LEFT,
  FLOAT_BOUNDARY_RIGHT,
  FLOAT_LEFT,
  FLOAT_MATCHES,
  FLOAT_RIGHT,
  MAXIMUM_FLOAT_TIME,
  MAXIMUM_TIME,
  mergeAsOf,
  MINIMUM_FLOAT_TICK,
  MINIMUM_TIME,
  MISSING_ROW,
  WORD_LEFT,
  WORD_MATCHES,
  WORD_RIGHT
} from './asof-join-reference';

const GUARD = 0x12345678;

type AsOfJoinFrame<Time> = {tolerance?: Time; rightMask?: readonly number[]};

async function checkJoin<Time extends number | bigint>(
  device: Device,
  format: 'float32' | 'uint32x2',
  left: AsOfJoinSide<Time>,
  right: AsOfJoinSide<Time>,
  frames: readonly AsOfJoinFrame<Time>[] = [{}]
) {
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const leftCount = left.timestamps.length;
  const firstTolerance = frames[0].tolerance;
  const floatParameters =
    typeof firstTolerance === 'number'
      ? new GPUParameterBuffer(device, {id: 'duration', format: 'float32', length: 1})
      : undefined;
  const wordParameters =
    typeof firstTolerance === 'bigint'
      ? new GPUParameterBuffer(device, {id: 'duration', format: 'uint32', length: 2})
      : undefined;

  function upload<Format extends 'float32' | 'uint32' | 'uint32x2'>(
    id: string,
    values: Uint32Array | Float32Array,
    viewFormat: Format,
    length: number
  ) {
    const leadingWords = length === 0 ? 1 : 3;
    const paddingWords = length === 0 ? leadingWords : leadingWords + 2;
    const padded =
      values instanceof Float32Array
        ? new Float32Array(values.length + paddingWords)
        : new Uint32Array(values.length + paddingWords);
    padded.fill(GUARD);
    padded.set(values, leadingWords);
    const buffer = createInputBuffer(device, padded);
    buffers.push(buffer);
    const handle = graph.importBuffer(
      {id, byteLength: buffer.byteLength, usage: buffer.usage},
      buffer
    );
    return {
      buffer,
      view: graph.createDataView(handle, {
        format: viewFormat,
        length,
        byteOffset: leadingWords * Uint32Array.BYTES_PER_ELEMENT
      })
    };
  }

  function uploadSide(name: string, side: AsOfJoinSide<Time>) {
    const times =
      format === 'float32'
        ? Float32Array.from(side.timestamps, Number)
        : getInt64TimeWords(BigInt64Array.from(side.timestamps, value => BigInt(value)));
    const length = side.timestamps.length;
    return {
      timestamps: upload(`${name}-times`, times, format, length).view,
      groupIds: side.groupIds
        ? upload(`${name}-groups`, Uint32Array.from(side.groupIds), 'uint32', length).view
        : undefined,
      sourceIds: side.sourceIds
        ? upload(`${name}-ids`, Uint32Array.from(side.sourceIds), 'uint32', length).view
        : undefined,
      mask: side.mask
        ? upload(`${name}-mask`, Uint32Array.from(side.mask), 'uint32', length)
        : undefined
    };
  }

  function allocateOutput(name: string, length: number, extraCapacity: number) {
    const buffer = createOutputBuffer(device, length + extraCapacity + 2);
    buffers.push(buffer);
    buffer.write(new Uint32Array(length + extraCapacity + 2).fill(GUARD));
    const view = importGraphBuffer(graph, name, buffer, 'uint32');
    return {
      buffer,
      view: graph.createDataView(view.buffer, {
        format: 'uint32',
        byteOffset: 4,
        length: length + extraCapacity
      })
    };
  }

  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    const leftInput = uploadSide('left', left);
    const rightInput = uploadSide('right', right);
    const rightRows = allocateOutput('right-rows', leftCount, 1);
    const validity = allocateOutput('validity', leftCount, 1);
    const leftIds = left.sourceIds ? allocateOutput('left-source-output', leftCount, 1) : undefined;
    const rightIds = right.sourceIds
      ? allocateOutput('right-source-output', leftCount, 1)
      : undefined;
    const count = allocateOutput('count', 1, 0);
    graph.add(
      new GPUAsOfJoin({
        leftTimestamps: leftInput.timestamps,
        rightTimestamps: rightInput.timestamps,
        leftGroupIds: leftInput.groupIds,
        rightGroupIds: rightInput.groupIds,
        leftSourceIds: leftInput.sourceIds,
        rightSourceIds: rightInput.sourceIds,
        leftMask: leftInput.mask?.view,
        rightMask: rightInput.mask?.view,
        parameters: floatParameters?.importToGraph(graph) ?? wordParameters?.importToGraph(graph),
        output: {
          rightRows: rightRows.view,
          validity: validity.view,
          leftIds: leftIds?.view,
          rightIds: rightIds?.view,
          status: {count: count.view}
        }
      })
    );
    compiled = graph.compile();

    for (const {tolerance, rightMask} of frames) {
      if (typeof tolerance === 'number') {
        // A caller may bypass the packer. A malformed resident tolerance must clear live matches.
        floatParameters!.write(
          Number.isNaN(tolerance)
            ? new Float32Array([NaN])
            : getGPUAsOfJoinParameterValues(tolerance)
        );
      }
      if (typeof tolerance === 'bigint') {
        wordParameters!.write(getGPUAsOfJoinParameterValues(tolerance));
      }
      if (rightMask) {
        const {buffer, view} = rightInput.mask!;
        buffer.write(Uint32Array.from(rightMask), view.byteOffset);
      }
      submitGraph(device, compiled);
      const expected = mergeAsOf(left, {...right, mask: rightMask ?? right.mask}, tolerance);
      expect(await readUint32(rightRows.buffer)).toEqual([
        GUARD,
        ...expected.rightRows,
        GUARD,
        GUARD
      ]);
      expect(await readUint32(validity.buffer)).toEqual([
        GUARD,
        ...expected.validity,
        GUARD,
        GUARD
      ]);
      expect(await readUint32(count.buffer)).toEqual([GUARD, expected.count, GUARD]);
      if (leftIds) {
        expect(await readUint32(leftIds.buffer)).toEqual([
          GUARD,
          ...expected.leftIds!,
          GUARD,
          GUARD
        ]);
      }
      if (rightIds) {
        expect(await readUint32(rightIds.buffer)).toEqual([
          GUARD,
          ...expected.rightIds!,
          GUARD,
          GUARD
        ]);
      }
    }
  } finally {
    compiled?.destroy();
    floatParameters?.destroy();
    wordParameters?.destroy();
    for (const buffer of buffers) buffer.destroy();
  }
}

it('matches grouped scalar rows and clears stale matches on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  expect(mergeAsOf(FLOAT_LEFT, FLOAT_RIGHT, 0.75).rightRows).toEqual(FLOAT_MATCHES);
  await checkJoin(device, 'float32', FLOAT_LEFT, FLOAT_RIGHT, [
    {tolerance: 0.75},
    {tolerance: 0},
    {tolerance: NaN},
    {tolerance: 0.75, rightMask: FLOAT_RIGHT.timestamps.map(() => 0)},
    {tolerance: 0.75, rightMask: FLOAT_RIGHT.mask}
  ]);
});

it('finds the predecessor in an interleaved group and skips an interior NaN', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const left = {timestamps: [3], groupIds: [1]};
  const right = {timestamps: [1, 2, 3], groupIds: [0, 1, 0]};
  expect(mergeAsOf(left, right).rightRows).toEqual([1]);
  await checkJoin(device, 'float32', left, right);
  const rightWithNaN = {timestamps: [1, NaN, 3]};
  expect(mergeAsOf({timestamps: [3]}, rightWithNaN).rightRows).toEqual([2]);
  await checkJoin(device, 'float32', {timestamps: [3]}, rightWithNaN);
});

it('compares packed scalar tolerances at exact boundaries without rounding the gap', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const cases = [
    {tolerance: 1, matches: [MISSING_ROW, 4, MISSING_ROW, MISSING_ROW, 5, 5, 6, 1]},
    {tolerance: MAXIMUM_FLOAT_TIME, matches: [2, 4, MISSING_ROW, 3, 5, 5, 6, 1]},
    {
      tolerance: MINIMUM_FLOAT_TICK,
      matches: [
        MISSING_ROW,
        MISSING_ROW,
        MISSING_ROW,
        MISSING_ROW,
        5,
        MISSING_ROW,
        MISSING_ROW,
        MISSING_ROW
      ]
    }
  ];
  for (const {tolerance, matches} of cases) {
    expect(mergeAsOf(FLOAT_BOUNDARY_LEFT, FLOAT_BOUNDARY_RIGHT, tolerance).rightRows).toEqual(
      matches
    );
  }
  await checkJoin(device, 'float32', FLOAT_BOUNDARY_LEFT, FLOAT_BOUNDARY_RIGHT, cases);
});

it('compares signed word keys exactly across signs, borrows and distant epochs', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  expect(mergeAsOf(WORD_LEFT, WORD_RIGHT, 1n).rightRows).toEqual(WORD_MATCHES);
  await checkJoin(device, 'uint32x2', WORD_LEFT, WORD_RIGHT, [{tolerance: 1n}]);
  const left = {timestamps: [MAXIMUM_TIME, 0n, -1n, MINIMUM_TIME]};
  const right = {timestamps: [MINIMUM_TIME]};
  await checkJoin(device, 'uint32x2', left, right, [
    {tolerance: (1n << 63n) - 1n},
    {tolerance: (1n << 64n) - 2n},
    {tolerance: (1n << 64n) - 1n}
  ]);
});

it('keeps unsigned group order and skips masked gaps in the signed-word index', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const highGroup = 0x80000003;
  const left = {
    timestamps: [-1n, -1n, 1n, 1n],
    groupIds: [highGroup, 5, 6, highGroup]
  };
  const right = {
    timestamps: [-2n, 22n, -3n, -1n, 0n],
    groupIds: [5, 5, highGroup, highGroup, highGroup],
    mask: [1, 0, 1, 1, 1]
  };
  expect(mergeAsOf(left, right, 1n).rightRows).toEqual([3, 0, MISSING_ROW, 4]);
  await checkJoin(device, 'uint32x2', left, right, [{tolerance: 1n}]);
});

it('keeps stable source indices across scan blocks with no tolerance buffer', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const left = {timestamps: [126, 127, 128, 129, 130, -1]};
  const right = {
    timestamps: Array.from({length: 260}, (_, index) => Math.floor(index / 2)),
    mask: Array.from({length: 260}, (_, index) => Number(![254, 255, 256, 259].includes(index)))
  };
  expect(mergeAsOf(left, right).rightRows).toEqual([253, 253, 257, 258, 258, MISSING_ROW]);
  await checkJoin(device, 'float32', left, right);
});

it('keeps duplicate ties stable across radix sort workgroups', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const left = {timestamps: [51, 51, 52], groupIds: [1, 0, 2]};
  const right = {
    timestamps: Array.from({length: 260}, (_, index) => Math.floor(index / 5)),
    groupIds: Array.from({length: 260}, (_, index) => index % 2),
    mask: Array.from({length: 260}, (_, index) => Number(index !== 257))
  };
  expect(mergeAsOf(left, right).rightRows).toEqual([259, 258, MISSING_ROW]);
  await checkJoin(device, 'float32', left, right);
});

it('publishes results when either empty input ends at its buffer boundary', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await checkJoin(
    device,
    'uint32x2',
    {timestamps: [0n], sourceIds: [98]},
    {
      timestamps: [],
      sourceIds: []
    }
  );
  await checkJoin(device, 'float32', {timestamps: [12]}, {timestamps: []});
  await checkJoin(device, 'float32', {timestamps: [], sourceIds: []}, {timestamps: [0]});
});

it('encodes and writes disjoint output slices of one imported handle', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const left = createInputBuffer(device, new Float32Array([2]));
  const right = createInputBuffer(device, new Float32Array([1]));
  const shared = createOutputBuffer(device, 65);
  const count = createOutputBuffer(device, 1);
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    const expected = new Uint32Array(65).fill(GUARD);
    shared.write(expected);
    expected[0] = 0;
    expected[64] = 1;
    const {buffer: handle} = importGraphBuffer(graph, 'shared-output', shared, 'uint32');
    graph.add(
      new GPUAsOfJoin({
        leftTimestamps: importGraphBuffer(graph, 'left', left, 'float32'),
        rightTimestamps: importGraphBuffer(graph, 'right', right, 'float32'),
        output: {
          rightRows: graph.createDataView(handle, {format: 'uint32', length: 1}),
          validity: graph.createDataView(handle, {format: 'uint32', length: 1, byteOffset: 256}),
          status: {count: importGraphBuffer(graph, 'count', count, 'uint32')}
        }
      })
    );
    compiled = graph.compile();
    submitGraph(device, compiled);
    expect(await readUint32(shared)).toEqual(Array.from(expected));
    expect(await readUint32(count)).toEqual([1]);
  } finally {
    compiled?.destroy();
    for (const buffer of [count, shared, right, left]) buffer.destroy();
  }
});
