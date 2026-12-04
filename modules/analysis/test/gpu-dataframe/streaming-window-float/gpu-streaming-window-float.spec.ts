// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  getGPUStreamingWindowAggregationParameterValues,
  GPU_STREAMING_WINDOW_AGGREGATION_FLOAT_SUMMARY_WORD_COUNT,
  GPU_STREAMING_WINDOW_AGGREGATION_PARAMETER_LENGTH,
  GPUStreamingWindowAggregation
} from '../../../src/dataframe-analysis/streaming-window/index';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {createOutputBuffer, readUint32, submitGraph} from '../../utils/gpu-contributor-test-utils';
import {
  FLOAT_WINDOW_BATCH_CAPACITY,
  FLOAT_WINDOW_CAPACITY_FRAMES,
  FLOAT_WINDOW_FRAMES,
  FLOAT_WINDOW_GROUP_COUNT,
  FLOAT_WINDOW_RESIDENT_CAPACITY,
  FLOAT_WINDOW_SQUARE_OVERFLOW_RESET
} from './streaming-window-float-fixture';
import {
  getFloatBits,
  replayFloatWindows,
  type FloatWindowFrame
} from './streaming-window-float-oracle';

const PADDING_WORD = 0x85ab75de;
const STALE_WORD = 0xccbadbad;

function getTimeBits(time: bigint): number[] {
  return [Number(BigInt.asUintN(32, time)), Number(BigInt.asUintN(32, time >> 32n))];
}

function packFrame(frame: FloatWindowFrame) {
  const batchLength = FLOAT_WINDOW_GROUP_COUNT * FLOAT_WINDOW_BATCH_CAPACITY;
  const times = new Uint32Array(batchLength * 2).fill(0x7fffffff);
  const values = new Float32Array(batchLength).fill(Infinity);
  const mask = new Uint32Array(batchLength).fill(5);
  const counts = Uint32Array.from(frame.groups, rows => rows.length);
  for (const [group, rows] of frame.groups.entries()) {
    const packedRows = rows.slice(0, FLOAT_WINDOW_BATCH_CAPACITY);
    for (const [slot, [time, value, keep = true]] of packedRows.entries()) {
      const row = group * FLOAT_WINDOW_BATCH_CAPACITY + slot;
      times.set(getTimeBits(time), 2 * row);
      values[row] = value;
      mask[row] = keep ? 5 : 0;
    }
  }
  const parameters = getGPUStreamingWindowAggregationParameterValues({
    start: frame.start,
    end: frame.end >= frame.start ? frame.end : frame.start,
    reset: frame.resetWord === 1
  });
  // Submit malformed words directly as a GPU-side producer could do.
  parameters.set(getTimeBits(frame.end), 2);
  parameters[4] = frame.resetWord ?? 0;
  return {times, values, mask, counts, parameters};
}

async function checkReplay(
  frames: readonly FloatWindowFrame[],
  masked: boolean,
  residentRowCapacity: number = FLOAT_WINDOW_RESIDENT_CAPACITY
) {
  const testDevice = await getWebGPUTestDevice();
  requireTestDevice(testDevice);
  const device = testDevice;
  const graph = new GPUCommandGraph(device, {id: 'streaming-float-window-replay'});
  const buffers: Buffer[] = [];
  const groupCount = FLOAT_WINDOW_GROUP_COUNT;
  const batchRowCapacity = FLOAT_WINDOW_BATCH_CAPACITY;
  const summaryWordCount = GPU_STREAMING_WINDOW_AGGREGATION_FLOAT_SUMMARY_WORD_COUNT;

  function allocate<Format extends 'uint32' | 'uint32x2' | 'uint32x3' | 'float32'>(
    name: string,
    format: Format,
    length: number,
    wordsPerRow = 1
  ) {
    const wordCount = length * wordsPerRow;
    const prefixWords = buffers.length + 1;
    const byteOffset = prefixWords * Uint32Array.BYTES_PER_ELEMENT;
    const padding = new Uint32Array(prefixWords).fill(PADDING_WORD);
    const buffer = createOutputBuffer(device, prefixWords + wordCount);
    buffers.push(buffer);
    buffer.write(padding);
    const handle = graph.importBuffer(
      {id: name, byteLength: buffer.byteLength, usage: buffer.usage},
      buffer
    );
    return {
      view: graph.createDataView(handle, {format, length, byteOffset}),
      write: (words: Uint32Array | Float32Array) => buffer.write(words, byteOffset),
      poison: () => buffer.write(new Uint32Array(wordCount).fill(STALE_WORD), byteOffset),
      read: async () => {
        const words = await readUint32(buffer);
        expect(words.slice(0, prefixWords), `${name} padding`).toEqual([...padding]);
        return words.slice(prefixWords);
      }
    };
  }

  try {
    const timestamps = allocate('timestamps', 'uint32x2', groupCount * batchRowCapacity, 2);
    const values = allocate('values', 'float32', groupCount * batchRowCapacity);
    const mask = masked ? allocate('mask', 'uint32', groupCount * batchRowCapacity) : undefined;
    const batchCounts = allocate('batch-counts', 'uint32', groupCount);
    const parameters = allocate(
      'parameters',
      'uint32',
      GPU_STREAMING_WINDOW_AGGREGATION_PARAMETER_LENGTH
    );
    const rows = allocate('rows', 'uint32x3', groupCount * residentRowCapacity, 3);
    const summary = allocate('summary', 'uint32', groupCount * summaryWordCount);
    const window = allocate('window', 'uint32', GPU_STREAMING_WINDOW_AGGREGATION_PARAMETER_LENGTH);
    rows.poison();
    summary.poison();
    window.write(Uint32Array.of(STALE_WORD, STALE_WORD, STALE_WORD, STALE_WORD, 0));

    const count = allocate('count', 'uint32', groupCount);
    const sum = allocate('sum', 'float32', groupCount);
    const sumOfSquares = allocate('squares', 'float32', groupCount);
    const minimum = allocate('minimum', 'float32', groupCount);
    const maximum = allocate('maximum', 'float32', groupCount);
    const validity = allocate('validity', 'uint32', groupCount);
    const complete = allocate('complete', 'uint32', 1);
    const candidateOverflow = allocate('candidate-overflow', 'uint32', 1);
    const statusValidity = allocate('status-validity', 'uint32', 1);
    const sumOverflow = allocate('sum-overflow', 'uint32', 1);
    const invalidCount = allocate('invalid-count', 'uint32', 1);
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
        batchRowCounts: batchCounts.view,
        parameters: parameters.view,
        state: {rows: rows.view, summary: summary.view, window: window.view},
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
            validity: statusValidity.view,
            sumOverflow: sumOverflow.view,
            invalidCount: invalidCount.view
          }
        }
      })
    );

    const statistics = {count, sum, sumOfSquares, minimum, maximum, validity} as const;
    const statuses = {
      complete,
      candidateOverflow,
      validity: statusValidity,
      sumOverflow,
      invalidCount
    } as const;
    const readState = async () => {
      const [rowWords, summaryWords, windowWords] = await Promise.all([
        rows.read(),
        summary.read(),
        window.read()
      ]);
      return {rowWords, summaryWords, windowWords};
    };
    const expected = replayFloatWindows(frames, batchRowCapacity, residentRowCapacity);
    const compiled = graph.compile();
    try {
      let previousState = await readState();
      for (const [frameIndex, frame] of frames.entries()) {
        const batch = packFrame(frame);
        timestamps.write(batch.times);
        values.write(batch.values);
        mask?.write(batch.mask);
        batchCounts.write(batch.counts);
        parameters.write(batch.parameters);
        for (const port of [...Object.values(statistics), ...Object.values(statuses)])
          port.poison();
        submitGraph(device, compiled);

        const expectedFrame = expected[frameIndex];
        // Word-for-word parity checks the correctly rounded values and also rejects any NaN.
        await Promise.all([
          ...Object.entries(statistics).map(async ([key, port]) => {
            const name = key as keyof typeof statistics;
            expect(await port.read(), `${name} at frame ${frameIndex}`).toEqual(
              expectedFrame.groups.map(group => group[name])
            );
          }),
          ...Object.entries(statuses).map(async ([key, port]) => {
            const name = key as keyof typeof statuses;
            expect(await port.read(), `status.${name} at frame ${frameIndex}`).toEqual([
              expectedFrame.status[name]
            ]);
          })
        ]);
        const state = await readState();
        const message = `persistent state at frame ${frameIndex}`;
        if (expectedFrame.status.complete === 0) {
          expect(state, message).toEqual(previousState);
        } else {
          expect(state.windowWords, message).toEqual([...batch.parameters.subarray(0, 4), 1]);
          expect(state.summaryWords, message).toEqual(
            expectedFrame.groups.flatMap(group => [
              group.count,
              group.sum,
              group.sumOfSquares,
              group.minimum,
              group.maximum,
              ...getTimeBits(group.earliest)
            ])
          );
          const occupiedRows = expectedFrame.groups.map((group, groupIndex) => {
            const base = groupIndex * residentRowCapacity * 3;
            return state.rowWords.slice(base, base + group.count * 3);
          });
          expect(occupiedRows, message).toEqual(
            expectedFrame.groups.map(group =>
              group.retained.flatMap(([time, value]) => [...getTimeBits(time), getFloatBits(value)])
            )
          );
        }
        previousState = state;
      }
    } finally {
      compiled.destroy();
    }
  } finally {
    for (const buffer of buffers) buffer.destroy();
  }
}

it('matches a fresh window rebuild and rolls back across workgroups', async () => {
  await checkReplay(FLOAT_WINDOW_FRAMES, true);
});

it('counts survivors against capacity and commits the same batch after expiry', async () => {
  await checkReplay(FLOAT_WINDOW_CAPACITY_FRAMES, true);
});

it('reports square overflow when the single observation fits its resident slot', async () => {
  await checkReplay([FLOAT_WINDOW_SQUARE_OVERFLOW_RESET], true, 1);
});

it('replays without a mask buffer', async () => {
  const frames = FLOAT_WINDOW_FRAMES.slice(1, 3).map(frame => ({
    ...frame,
    groups: frame.groups.map(rows => rows.filter(([, , keep = true]) => keep))
  }));
  await checkReplay(frames, false);
});
