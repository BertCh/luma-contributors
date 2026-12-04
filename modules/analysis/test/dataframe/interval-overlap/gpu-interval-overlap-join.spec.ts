// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPUIntervalOverlapJoin,
  type GPUIntervalOverlapJoinStatus
} from '../../../src/dataframe-analysis/interval-overlap/index';
import {INTERVAL_OVERLAP_JOIN_STATUS_FIELDS} from '../../../src/dataframe-analysis/interval-overlap/interval-overlap-parameters';
import {getInt64TimeWords} from '../../../src/dataframe-analysis/time-window-filter/time-words';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {createOutputBuffer, readUint32, submitGraph} from '../../utils/gpu-contributor-test-utils';
import {
  EXPECTED_PAIRS,
  intersectIntervals,
  LEFT_INTERVALS,
  RIGHT_INTERVALS,
  type Interval,
  type Pair
} from './interval-overlap-reference';

const GUARD = 0x12345678;
const WORD_BYTES = Uint32Array.BYTES_PER_ELEMENT;
type JoinFrame = {
  left: readonly Interval[];
  right: readonly Interval[];
  expected?: ReturnType<typeof intersectIntervals>;
};

async function compareFrames(
  device: Device,
  capacity: number,
  frames: readonly JoinFrame[],
  {masks = true, identities = true} = {}
) {
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  let compiled: ReturnType<typeof graph.compile> | undefined;

  function allocate<Format extends 'uint32' | 'uint32x2'>(
    name: string,
    format: Format,
    length: number
  ) {
    const wordLength = length * (format === 'uint32x2' ? 2 : 1);
    const buffer = createOutputBuffer(device, wordLength + (length === 0 ? 1 : 2));
    buffers.push(buffer);
    const handle = graph.importBuffer(
      {id: name, byteLength: buffer.byteLength, usage: buffer.usage},
      buffer
    );
    const view = graph.createDataView(handle, {format, length, byteOffset: WORD_BYTES});
    return {buffer, view};
  }

  function allocateSide(side: string, count: number) {
    const starts = allocate(`${side}-start`, 'uint32x2', count);
    const ends = allocate(`${side}-end`, 'uint32x2', count);
    const mask = masks ? allocate(`${side}-mask`, 'uint32', count) : undefined;
    const ids = identities ? allocate(`${side}-ids`, 'uint32', count) : undefined;
    return {
      starts: starts.view,
      ends: ends.view,
      mask: mask?.view,
      ids: ids?.view,
      write(intervals: readonly Interval[]) {
        if (intervals.length === 0) return;
        starts.buffer.write(
          getInt64TimeWords(BigInt64Array.from(intervals, interval => interval.start ?? 0n)),
          WORD_BYTES
        );
        ends.buffer.write(
          getInt64TimeWords(BigInt64Array.from(intervals, interval => interval.end ?? 0n)),
          WORD_BYTES
        );
        mask?.buffer.write(
          Uint32Array.from(intervals, interval =>
            interval.start === null || interval.end === null ? 0 : (interval.mask ?? 1)
          ),
          WORD_BYTES
        );
        ids?.buffer.write(
          Uint32Array.from(intervals, interval => interval.sourceId),
          WORD_BYTES
        );
      }
    };
  }

  function allocateOutput(name: string, length: number) {
    const output = allocate(name, 'uint32', length);
    const expected = new Uint32Array(output.buffer.byteLength / WORD_BYTES).fill(GUARD);
    output.buffer.write(expected);
    return {
      view: output.view,
      async expectPrefix(values: readonly number[]) {
        expected.set(values, 1);
        expect(await readUint32(output.buffer), name).toEqual(Array.from(expected));
      }
    };
  }

  try {
    const left = allocateSide('left', frames[0].left.length);
    const right = allocateSide('right', frames[0].right.length);
    const leftRows = allocateOutput('left-rows-out', capacity);
    const rightRows = allocateOutput('right-rows-out', capacity);
    const leftIds = identities ? allocateOutput('left-ids-out', capacity) : undefined;
    const rightIds = identities ? allocateOutput('right-ids-out', capacity) : undefined;
    const status = {
      count: allocateOutput('count-out', 1),
      requiredCount: allocateOutput('required-count-out', 1),
      overflow: allocateOutput('overflow-out', 1),
      complete: allocateOutput('complete-out', 1),
      maskedCount: allocateOutput('masked-count-out', 1),
      emptyCount: allocateOutput('empty-count-out', 1),
      invalidCount: allocateOutput('invalid-count-out', 1)
    };
    const statusViews = Object.fromEntries(
      INTERVAL_OVERLAP_JOIN_STATUS_FIELDS.map(field => [field, status[field].view])
    ) as GPUIntervalOverlapJoinStatus;
    graph.add(
      new GPUIntervalOverlapJoin({
        leftStarts: left.starts,
        leftEnds: left.ends,
        rightStarts: right.starts,
        rightEnds: right.ends,
        temporalContext: {
          encoding: 'int64-words',
          epoch: 'unix',
          unit: 'nanosecond',
          axis: {kind: 'irregular'}
        },
        leftMask: left.mask,
        rightMask: right.mask,
        leftSourceIds: left.ids,
        rightSourceIds: right.ids,
        output: {
          leftRows: leftRows.view,
          rightRows: rightRows.view,
          leftIds: leftIds?.view,
          rightIds: rightIds?.view,
          status: statusViews
        }
      })
    );
    compiled = graph.compile();
    for (const frame of frames) {
      left.write(frame.left);
      right.write(frame.right);
      submitGraph(device, compiled);
      const expected = frame.expected ?? intersectIntervals(frame.left, frame.right, capacity);
      await leftRows.expectPrefix(expected.pairs.map(([leftRow]) => leftRow));
      await rightRows.expectPrefix(expected.pairs.map(([, rightRow]) => rightRow));
      await leftIds?.expectPrefix(expected.pairs.map(([leftRow]) => frame.left[leftRow].sourceId));
      await rightIds?.expectPrefix(
        expected.pairs.map(([, rightRow]) => frame.right[rightRow].sourceId)
      );
      for (const field of INTERVAL_OVERLAP_JOIN_STATUS_FIELDS) {
        await status[field].expectPrefix([expected.status[field]]);
      }
    }
  } finally {
    compiled?.destroy();
    for (const buffer of buffers) buffer.destroy();
  }
}

it('matches the bigint oracle in both pair directions and replaces live results on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rightMasked = RIGHT_INTERVALS.map(interval => ({...interval, mask: 0}));
  const rightMoved = RIGHT_INTERVALS.map((interval, row) =>
    row === 1 ? {...interval, start: LEFT_INTERVALS[0].start, sourceId: 800} : interval
  );
  await compareFrames(device, 16, [
    {left: LEFT_INTERVALS, right: RIGHT_INTERVALS},
    {left: LEFT_INTERVALS, right: rightMasked},
    {left: LEFT_INTERVALS, right: rightMoved}
  ]);
}, 30000);

it('publishes a deterministic truncated prefix and handles zero capacity and empty tables', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await compareFrames(device, 3, [{left: LEFT_INTERVALS, right: RIGHT_INTERVALS}]);
  await compareFrames(device, 0, [{left: LEFT_INTERVALS, right: RIGHT_INTERVALS}]);
  await compareFrames(device, 2, [{left: [], right: RIGHT_INTERVALS}]);
  await compareFrames(device, 2, [{left: LEFT_INTERVALS, right: []}]);
  await compareFrames(device, 0, [{left: [], right: []}]);
}, 30000);

it('orders shuffled Int64 starts through radix sorting and truncates inside a stable tie', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const wordBoundary = 1n << 32n;
  const startTimes = [
    -9n,
    -1n,
    0n,
    wordBoundary - 2n,
    wordBoundary - 1n,
    wordBoundary,
    wordBoundary + 1n
  ];
  // A bijection on 257 rows gives unsorted starts on the first size above the bitonic cutoff.
  const shuffled = Array.from({length: 257}, (_, row): Interval => {
    const permutationIndex = (73 * row + 101) % 257;
    const start = startTimes[permutationIndex % startTimes.length];
    return {start, end: start + 1n, sourceId: 9_100 + 3 * permutationIndex};
  });
  const outer: readonly Interval[] = [{start: -10n, end: wordBoundary + 3n, sourceId: 5_001}];

  // Five earlier starts occur 37 times each. Keep 13 rows from the next equal-start group.
  const capacity = 5 * 37 + 13;
  const ordered = intersectIntervals(shuffled, outer, 257).pairs;
  expect(shuffled[ordered[capacity - 1][0]].start).toBe(wordBoundary);
  expect(shuffled[ordered[capacity][0]].start).toBe(wordBoundary);
  await compareFrames(device, 257, [{left: outer, right: shuffled}]);
  await compareFrames(device, capacity, [{left: shuffled, right: outer}]);
}, 30000);

it('saturates counts above uint32 without letting wrapped owners overwrite the pair prefix', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const interval: Interval = {start: 0n, end: 1n, sourceId: 0};
  // 65,536^2 is 2^32. The final left row would otherwise reuse the first owner's offset.
  const left = Array<Interval>(65537).fill(interval);
  const right = Array<Interval>(65536).fill(interval);
  const capacity = 300;
  const pairs = Array.from({length: capacity}, (_, rightRow): Pair => [0, rightRow]);
  await compareFrames(
    device,
    capacity,
    [
      {
        left,
        right,
        expected: {
          pairs,
          status: {
            count: capacity,
            requiredCount: 0xffffffff,
            overflow: 1,
            complete: 0,
            maskedCount: 0,
            emptyCount: 0,
            invalidCount: 0
          }
        }
      }
    ],
    {masks: false, identities: false}
  );
}, 30000);

it('agrees with a DuckDB BIGINT range join on the exact-time fixture', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const duckdb = await import('@duckdb/duckdb-wasm');
  const {default: mainModule} = await import('@duckdb/duckdb-wasm/dist/duckdb-eh.wasm?url');
  const {default: workerUrl} = await import(
    '@duckdb/duckdb-wasm/dist/duckdb-browser-eh.worker.js?url'
  );
  const worker = new Worker(workerUrl);
  const database = new duckdb.AsyncDuckDB(new duckdb.VoidLogger(), worker);
  const sqlTime = (value: bigint | null) =>
    value === null ? 'NULL::BIGINT' : `CAST('${value}' AS BIGINT)`;
  const sqlRows = (intervals: readonly Interval[]) =>
    intervals
      .map(
        ({start, end, mask}, row) =>
          `(${row}, ${sqlTime(mask === 0 ? null : start)}, ${sqlTime(end)})`
      )
      .join(', ');
  try {
    await database.instantiate(mainModule);
    await database.open({});
    const connection = await database.connect();
    try {
      const table = await connection.query(`
        WITH left_intervals(row_id, start_time, end_time) AS (VALUES ${sqlRows(LEFT_INTERVALS)}),
             right_intervals(row_id, start_time, end_time) AS (VALUES ${sqlRows(RIGHT_INTERVALS)})
        SELECT lhs.row_id AS left_row, rhs.row_id AS right_row
        FROM left_intervals lhs
        JOIN right_intervals rhs
          ON lhs.start_time < rhs.end_time AND rhs.start_time < lhs.end_time
        WHERE lhs.start_time < lhs.end_time AND rhs.start_time < rhs.end_time
        ORDER BY
          CASE WHEN lhs.start_time <= rhs.start_time THEN 0 ELSE 1 END,
          CASE WHEN lhs.start_time <= rhs.start_time THEN lhs.row_id ELSE rhs.row_id END,
          CASE WHEN lhs.start_time <= rhs.start_time THEN rhs.start_time ELSE lhs.start_time END,
          CASE WHEN lhs.start_time <= rhs.start_time THEN rhs.row_id ELSE lhs.row_id END
      `);
      const leftRows = table.getChild('left_row')!;
      const rightRows = table.getChild('right_row')!;
      const pairs = Array.from(
        leftRows,
        (value, index): Pair => [Number(value), Number(rightRows.get(index))]
      );
      const capacity = 16;
      const reference = intersectIntervals(LEFT_INTERVALS, RIGHT_INTERVALS, capacity);
      expect(pairs).toEqual(EXPECTED_PAIRS);
      expect(pairs).toEqual(reference.pairs);
      await compareFrames(device, capacity, [
        {
          left: LEFT_INTERVALS,
          right: RIGHT_INTERVALS,
          expected: {pairs, status: reference.status}
        }
      ]);
    } finally {
      await connection.close();
    }
  } finally {
    try {
      await database.terminate();
    } finally {
      worker.terminate();
    }
  }
}, 30000);
