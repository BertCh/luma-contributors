// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  getGPUStreamingWindowAggregationParameterValues,
  GPUStreamingWindowAggregation,
  GPU_STREAMING_WINDOW_AGGREGATION_PARAMETER_LENGTH,
  GPU_STREAMING_WINDOW_AGGREGATION_SUMMARY_WORD_COUNT
} from '../../../src/dataframe-analysis/streaming-window/index';
import {getInt64TimeWords} from '../../../src/dataframe-analysis/time-window-filter/time-words';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {createOutputBuffer, readUint32, submitGraph} from '../../utils/gpu-contributor-test-utils';
import {
  BATCH_CAPACITY,
  GROUP_COUNT,
  RESIDENT_CAPACITY,
  STREAMING_WINDOW_FRAMES
} from './streaming-window-fixtures';
import {
  replayStreamingWindowOracle,
  type StreamingWindowFrame,
  type StreamingWindowObservation
} from './streaming-window-oracle';

const PREFIX_WORD = 0x85ab75de;
const STALE_STATE_WORD = 0xccbadbad;
const UNPUBLISHED_WORD = 0xfaceb00c;
const WORD_MASK = 0xffffffffn;

function encodeWideInteger(value: bigint): number[] {
  // BigInt's shifts sign-extend, so the low three masked limbs are also the two's complement
  // encoding when value is negative.
  return [0n, 32n, 64n].map(shift => Number((value >> shift) & WORD_MASK));
}

function encodeBatch(frame: StreamingWindowFrame, groupCount: number, batchRowCapacity: number) {
  const length = groupCount * batchRowCapacity;
  const times = new BigInt64Array(length).fill((1n << 63n) - 1n);
  const values = new Int32Array(length).fill(987654321);
  const mask = new Uint32Array(length).fill(7);
  const counts = new Uint32Array(groupCount);
  for (const [groupIndex, rows] of frame.groups.entries()) {
    counts[groupIndex] = rows.length;
    // A malformed count can exceed the actual stride. Upload only the buffer's legal prefix.
    for (const [slot, [time, value, keep = true]] of rows.slice(0, batchRowCapacity).entries()) {
      const rowIndex = groupIndex * batchRowCapacity + slot;
      times[rowIndex] = time;
      values[rowIndex] = value;
      mask[rowIndex] = keep ? 7 : 0;
    }
  }
  const parameters = getGPUStreamingWindowAggregationParameterValues({
    start: frame.start,
    end: frame.end < frame.start ? frame.start : frame.end,
    reset: frame.reset
  });
  if (frame.end < frame.start) {
    parameters.set(getInt64TimeWords(BigInt64Array.of(frame.end)), 2);
  }
  if (frame.resetWord !== undefined) parameters[4] = frame.resetWord;
  return {times: getInt64TimeWords(times), values, mask, counts, parameters};
}

async function checkReplay({
  groupCount,
  batchRowCapacity,
  residentRowCapacity,
  frames,
  masked
}: {
  groupCount: number;
  batchRowCapacity: number;
  residentRowCapacity: number;
  frames: readonly StreamingWindowFrame[];
  masked: boolean;
}) {
  const testDevice = await getWebGPUTestDevice();
  requireTestDevice(testDevice);
  const device = testDevice;
  const graph = new GPUCommandGraph(device, {id: 'streaming-window-replay'});
  const buffers: Buffer[] = [];

  // Distinct packed offsets make a reference to another port's offset detectable.
  function allocate<Format extends 'uint32' | 'uint32x2' | 'uint32x3' | 'sint32'>(
    name: string,
    format: Format,
    rows: number,
    wordsPerRow: number,
    prefixWords: number
  ) {
    const wordCount = rows * wordsPerRow;
    const byteOffset = prefixWords * Uint32Array.BYTES_PER_ELEMENT;
    const buffer = createOutputBuffer(device, prefixWords + wordCount);
    buffers.push(buffer);
    const padding = new Uint32Array(prefixWords).fill(PREFIX_WORD);
    buffer.write(padding);
    const handle = graph.importBuffer(
      {id: name, byteLength: buffer.byteLength, usage: buffer.usage},
      buffer
    );
    const view = graph.createDataView(handle, {format, length: rows, byteOffset});
    return {
      view,
      write: (data: Uint32Array | Int32Array) => buffer.write(data, byteOffset),
      fill: (word: number) => buffer.write(new Uint32Array(wordCount).fill(word), byteOffset),
      read: async () => {
        const words = await readUint32(buffer);
        expect(words.slice(0, prefixWords), name).toEqual([...padding]);
        return words.slice(prefixWords);
      }
    };
  }

  try {
    const batchRows = groupCount * batchRowCapacity;
    const parameterLength = GPU_STREAMING_WINDOW_AGGREGATION_PARAMETER_LENGTH;
    const summaryLength = groupCount * GPU_STREAMING_WINDOW_AGGREGATION_SUMMARY_WORD_COUNT;
    const timestamps = allocate('timestamps', 'uint32x2', batchRows, 2, 1);
    const values = allocate('values', 'sint32', batchRows, 1, 2);
    const mask = masked ? allocate('mask', 'uint32', batchRows, 1, 3) : undefined;
    const counts = allocate('batch-row-counts', 'uint32', groupCount, 1, 4);
    const parameters = allocate('parameters', 'uint32', parameterLength, 1, 5);
    const resident = allocate('resident-rows', 'uint32x3', groupCount * residentRowCapacity, 3, 6);
    const summary = allocate('group-summaries', 'uint32', summaryLength, 1, 7);
    const windowState = allocate('window-state', 'uint32', parameterLength, 1, 8);
    resident.fill(STALE_STATE_WORD);
    summary.fill(STALE_STATE_WORD);
    windowState.write(
      Uint32Array.of(STALE_STATE_WORD, STALE_STATE_WORD, STALE_STATE_WORD, STALE_STATE_WORD, 0)
    );

    const count = allocate('count', 'uint32', groupCount, 1, 9);
    const sum = allocate('sum', 'uint32x3', groupCount, 3, 10);
    const sumOfSquares = allocate('sum-of-squares', 'uint32x3', groupCount, 3, 11);
    const minimum = allocate('minimum', 'sint32', groupCount, 1, 12);
    const maximum = allocate('maximum', 'sint32', groupCount, 1, 13);
    const validity = allocate('validity', 'uint32', groupCount, 1, 14);
    const complete = allocate('status-complete', 'uint32', 1, 1, 15);
    const candidateOverflow = allocate('status-candidate-overflow', 'uint32', 1, 1, 16);
    const statusValidity = allocate('status-validity', 'uint32', 1, 1, 17);
    graph.add(
      new GPUStreamingWindowAggregation({
        groupCount,
        batchRowCapacity,
        residentRowCapacity,
        temporalContext: {
          encoding: 'int64-words',
          unit: 'nanosecond',
          epoch: 'unix',
          axis: {kind: 'irregular'}
        },
        timestamps: timestamps.view,
        values: values.view,
        mask: mask?.view,
        batchRowCounts: counts.view,
        parameters: parameters.view,
        state: {rows: resident.view, summary: summary.view, window: windowState.view},
        output: {
          count: count.view,
          sum: sum.view,
          sumOfSquares: sumOfSquares.view,
          minimum: minimum.view,
          maximum: maximum.view,
          validity: validity.view,
          status: {
            complete: complete.view,
            candidateOverflow: candidateOverflow.view,
            validity: statusValidity.view
          }
        }
      })
    );

    const expected = replayStreamingWindowOracle(
      frames,
      groupCount,
      batchRowCapacity,
      residentRowCapacity
    );
    const readState = async () => {
      const [residentWords, summaryWords, windowWords] = await Promise.all([
        resident.read(),
        summary.read(),
        windowState.read()
      ]);
      return {residentWords, summaryWords, windowWords};
    };
    const stateByFrame: Awaited<ReturnType<typeof readState>>[] = [];
    const compiled = graph.compile();
    try {
      let previousState = await readState();
      for (const [frameIndex, frame] of frames.entries()) {
        const batch = encodeBatch(frame, groupCount, batchRowCapacity);
        const expectedFrame = expected[frameIndex];
        timestamps.write(batch.times);
        values.write(batch.values);
        counts.write(batch.counts);
        mask?.write(batch.mask);
        parameters.write(batch.parameters);
        if (expectedFrame.status.complete === 0) {
          // Prior contents would otherwise match the published result on every rejection.
          for (const destination of [
            count,
            sum,
            sumOfSquares,
            minimum,
            maximum,
            validity,
            complete,
            candidateOverflow,
            statusValidity
          ]) {
            destination.fill(UNPUBLISHED_WORD);
          }
        }
        submitGraph(device, compiled);

        const [
          countWords,
          sumWords,
          squareWords,
          minimumWords,
          maximumWords,
          groupFlags,
          completeWords,
          candidateOverflowWords,
          statusFlags
        ] = await Promise.all([
          count.read(),
          sum.read(),
          sumOfSquares.read(),
          minimum.read(),
          maximum.read(),
          validity.read(),
          complete.read(),
          candidateOverflow.read(),
          statusValidity.read()
        ]);
        expect(
          {
            count: countWords,
            sum: sumWords,
            sumOfSquares: squareWords,
            minimum: minimumWords.map(word => word | 0),
            maximum: maximumWords.map(word => word | 0),
            validity: groupFlags,
            status: {
              complete: completeWords[0],
              candidateOverflow: candidateOverflowWords[0],
              validity: statusFlags[0]
            }
          },
          `frame ${frameIndex}`
        ).toEqual({
          count: expectedFrame.groups.map(group => group.count),
          sum: expectedFrame.groups.flatMap(group => encodeWideInteger(group.sum)),
          sumOfSquares: expectedFrame.groups.flatMap(group =>
            encodeWideInteger(group.sumOfSquares)
          ),
          minimum: expectedFrame.groups.map(group => group.minimum),
          maximum: expectedFrame.groups.map(group => group.maximum),
          validity: expectedFrame.groups.map(group => group.validity),
          status: expectedFrame.status
        });
        const currentState = await readState();
        if (expectedFrame.status.complete === 0) {
          expect(currentState, `rejected frame ${frameIndex} state`).toEqual(previousState);
        } else {
          expect(currentState.windowWords).toEqual([...batch.parameters.subarray(0, 4), 1]);
        }
        stateByFrame.push(currentState);
        previousState = currentState;
      }
      return stateByFrame;
    } finally {
      compiled.destroy();
    }
  } finally {
    for (const buffer of buffers) buffer.destroy();
  }
}

it('replays insert, expiration, global rejection and reset against an exact history rebuild', async () => {
  const states = await checkReplay({
    groupCount: GROUP_COUNT,
    batchRowCapacity: BATCH_CAPACITY,
    residentRowCapacity: RESIDENT_CAPACITY,
    masked: true,
    frames: STREAMING_WINDOW_FRAMES
  });
  // In frame 5 group 2 holds four INT32_MIN rows. Check the raw wide limbs independently
  // of the summary reader as well as the statistic publication checked by checkReplay.
  expect(states[5].summaryWords.slice(22, 33)).toEqual([
    4, 0, 0xfffffffe, 0xffffffff, 0, 0, 1, 0x80000000, 0x80000000, 0xfffffffe, 0x00800000
  ]);
});

it('stores occupied rows and summaries in the documented packed layout', async () => {
  const [inserted, advanced] = await checkReplay({
    groupCount: 2,
    batchRowCapacity: 2,
    residentRowCapacity: 3,
    masked: true,
    frames: [
      {
        start: -2n,
        end: 5n,
        reset: true,
        groups: [
          [
            [-1n, -3],
            [2n, 5]
          ],
          [
            [4n, 7],
            [0n, -4]
          ]
        ]
      },
      {
        start: 1n,
        end: 6n,
        groups: [
          [[6n, 2]],
          [
            [3n, -8],
            [6n, 11]
          ]
        ]
      }
    ]
  });
  // Two occupied slots in each group. Group 1 begins at word 9, after three reserved slots.
  expect(inserted.residentWords.slice(0, 6)).toEqual([0xffffffff, 0xffffffff, 0xfffffffd, 2, 0, 5]);
  expect(inserted.residentWords.slice(9, 15)).toEqual([4, 0, 7, 0, 0, 0xfffffffc]);
  expect(inserted.summaryWords).toEqual([
    2, 2, 0, 0, 34, 0, 0, 0xfffffffd, 5, 0xffffffff, 0xffffffff, 2, 3, 0, 0, 65, 0, 0, 0xfffffffc,
    7, 0, 0
  ]);
  expect(advanced.residentWords.slice(0, 6)).toEqual([2, 0, 5, 6, 0, 2]);
  expect(advanced.residentWords.slice(9, 18)).toEqual([4, 0, 7, 3, 0, 0xfffffff8, 6, 0, 11]);
  expect(advanced.summaryWords).toEqual([
    2, 7, 0, 0, 29, 0, 0, 2, 5, 2, 0, 3, 10, 0, 0, 234, 0, 0, 0xfffffff8, 11, 3, 0
  ]);
});

it('commits unmasked rows and rejects across workgroups before mutating another group', async () => {
  const groupCount = 257;
  const firstBatch: StreamingWindowObservation[][] = Array.from({length: groupCount}, () => []);
  firstBatch[0] = [[7n, 6]];
  const secondBatch = firstBatch.map(rows => rows.slice());
  secondBatch[0] = [[8n, -5]];
  secondBatch[256] = [
    [8n, 1],
    [8n, 2]
  ];
  const [committed, rejected] = await checkReplay({
    groupCount,
    batchRowCapacity: 1,
    residentRowCapacity: 2,
    masked: false,
    frames: [
      {start: 6n, end: 7n, reset: true, groups: firstBatch},
      {start: 6n, end: 8n, groups: secondBatch}
    ]
  });
  expect(committed.residentWords.slice(0, 3)).toEqual([7, 0, 6]);
  expect(rejected).toEqual(committed);
});
