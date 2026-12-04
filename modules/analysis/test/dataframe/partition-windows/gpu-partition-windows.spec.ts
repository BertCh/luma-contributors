// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  getGPUPartitionWindowParameterValues,
  GPUPartitionWindows
} from '../../../src/dataframe-analysis/partition-windows/index';
import {getInt64TimeWords} from '../../../src/dataframe-analysis/time-window-filter/time-words';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {createOutputBuffer, readUint32, submitGraph} from '../../utils/gpu-contributor-test-utils';
import {
  evaluatePartitionWindows,
  EXACT_TOTAL_ROWS,
  FLOAT_ROWS,
  MASKED_OBSERVATION_RESULTS,
  MASKED_OBSERVATION_ROWS,
  MAXIMUM_INT64,
  MISSING_PARTITION_ID,
  NULL_PARTITION_RESULTS,
  NULL_PARTITION_ROWS,
  type PartitionWindowResult,
  type PartitionWindowRow,
  WORD_RESULTS,
  WORD_ROWS
} from './partition-window-oracle';

const GUARD = 0x12345678;
const NULL_VALUE_BITS = 0x7fc00000;

type WindowFrame = {
  rows: readonly PartitionWindowRow[];
  lagOffset?: number;
  leadOffset?: number;
  expected?: readonly PartitionWindowResult[];
};

function getValueBits(value: number | null): number {
  return value === null ? NULL_VALUE_BITS : new Uint32Array(new Float32Array([value]).buffer)[0];
}

async function checkWindowFrames(
  device: Device,
  format: 'float32' | 'uint32x2',
  frames: readonly WindowFrame[],
  {withTimestampValidity = false, withObservationValidity = false, withParameters = false} = {}
) {
  const graph = new GPUCommandGraph(device);
  const rowCount = frames[0].rows.length;
  const buffers: Buffer[] = [];
  function allocate<Format extends 'uint32' | 'uint32x2' | 'uint32x3' | 'float32'>(
    id: string,
    viewFormat: Format,
    length: number
  ) {
    const componentCount = viewFormat === 'uint32x3' ? 3 : viewFormat === 'uint32x2' ? 2 : 1;
    // A nonzero aligned-prefix offset exercises scalar addressing for all vector layouts.
    const wordCount = 1 + length * componentCount + 1;
    const buffer = createOutputBuffer(device, wordCount);
    buffers.push(buffer);
    buffer.write(new Uint32Array(wordCount).fill(GUARD));
    const handle = graph.importBuffer(
      {id, byteLength: buffer.byteLength, usage: buffer.usage},
      buffer
    );
    return {
      buffer,
      view: graph.createDataView(handle, {format: viewFormat, length, byteOffset: 4})
    };
  }

  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    const partitions = allocate('partitions', 'uint32', rowCount);
    const times = allocate('times', format, rowCount);
    const observations = allocate('values', 'float32', rowCount);
    const timestampValidity = withTimestampValidity
      ? allocate('time-validity', 'uint32', rowCount)
      : undefined;
    const observationValidity = withObservationValidity
      ? allocate('observation-validity', 'uint32', rowCount)
      : undefined;
    const parameters = withParameters ? allocate('parameters', 'uint32', 2) : undefined;

    const rank = allocate('rank', 'uint32', rowCount + 1);
    const lag = allocate('lag', 'float32', rowCount + 1);
    const lead = allocate('lead', 'float32', rowCount + 1);
    const sum = allocate('sum', 'float32', rowCount + 1);
    const validity = allocate('validity', 'uint32x3', rowCount + 1);
    const count = allocate('count', 'uint32', 1);
    graph.add(
      new GPUPartitionWindows({
        partitionIds: partitions.view,
        timestamps: times.view,
        timestampValidity: timestampValidity?.view,
        values: observations.view,
        observationValidity: observationValidity?.view,
        parameters: parameters?.view,
        output: {
          rank: rank.view,
          lag: lag.view,
          lead: lead.view,
          sum: sum.view,
          validity: validity.view,
          status: {count: count.view}
        }
      })
    );
    compiled = graph.compile();

    for (const {rows, lagOffset, leadOffset, expected: fixedExpectation} of frames) {
      expect(rows).toHaveLength(rowCount);
      if (rowCount > 0) {
        partitions.buffer.write(
          Uint32Array.from(rows, row => row.partitionId ?? MISSING_PARTITION_ID),
          4
        );
        if (format === 'uint32x2') {
          const signedTimes = BigInt64Array.from(rows, row =>
            BigInt(row.timestamp ?? row.nullTimestampPayload ?? MAXIMUM_INT64)
          );
          times.buffer.write(getInt64TimeWords(signedTimes), 4);
        } else {
          times.buffer.write(
            Float32Array.from(rows, row =>
              Number(row.timestamp ?? (timestampValidity ? -1000 : NaN))
            ),
            4
          );
        }
        observations.buffer.write(
          Float32Array.from(rows, row => row.value ?? NaN),
          4
        );
        timestampValidity?.buffer.write(
          Uint32Array.from(rows, row => Number(row.timestamp !== null)),
          4
        );
        observationValidity?.buffer.write(
          Uint32Array.from(rows, row => row.observationValidity ?? 1),
          4
        );
      }
      parameters?.buffer.write(getGPUPartitionWindowParameterValues(lagOffset, leadOffset), 4);

      submitGraph(device, compiled);
      const expected = fixedExpectation ?? evaluatePartitionWindows(rows, lagOffset, leadOffset);
      expect(await readUint32(count.buffer)).toEqual([GUARD, rowCount, GUARD]);
      expect(await readUint32(rank.buffer)).toEqual([
        GUARD,
        ...expected.map(result => result[0]),
        GUARD,
        GUARD
      ]);
      for (const [column, destination] of [
        [1, lag],
        [2, lead],
        [3, sum]
      ] as const) {
        expect(await readUint32(destination.buffer)).toEqual([
          GUARD,
          ...expected.map(result => getValueBits(result[column])),
          GUARD,
          GUARD
        ]);
      }
      const flags = expected.flatMap(([, lagValue, leadValue, sumValue]) =>
        [lagValue, leadValue, sumValue].map(value =>
          Number(value !== null && Number.isFinite(value))
        )
      );
      expect(await readUint32(validity.buffer)).toEqual([
        GUARD,
        ...flags,
        GUARD,
        GUARD,
        GUARD,
        GUARD
      ]);
    }
  } finally {
    compiled?.destroy();
    for (const buffer of buffers) buffer.destroy();
  }
}

it('scatters unsorted scalar windows and updates all rows and offsets on the same graph', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const revised = FLOAT_ROWS.slice()
    .reverse()
    .map((row, index) => ({
      ...row,
      value: index === 3 ? -0 : index === 7 ? Infinity : null
    }));
  await checkWindowFrames(
    device,
    'float32',
    [
      {rows: FLOAT_ROWS},
      {rows: revised, lagOffset: 0, leadOffset: 2},
      {rows: revised.map(row => ({...row, value: -Infinity}))}
    ],
    {withTimestampValidity: true, withParameters: true}
  );
});

it('ranks exact signed timestamps at wide epochs, tied words, and the null boundary', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await checkWindowFrames(device, 'uint32x2', [{rows: WORD_ROWS, expected: WORD_RESULTS}], {
    withTimestampValidity: true
  });
});

it('uses observation validity for finite payloads while preserving row positions', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await checkWindowFrames(
    device,
    'float32',
    [
      {rows: MASKED_OBSERVATION_ROWS, expected: MASKED_OBSERVATION_RESULTS},
      {
        rows: MASKED_OBSERVATION_ROWS.map(row => ({...row, observationValidity: 1})),
        expected: [
          [1, null, 2, 99],
          [2, 99, null, 101]
        ]
      }
    ],
    {withObservationValidity: true, withParameters: true}
  );
});

it('keeps both representations of the missing partition key in one partition', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await checkWindowFrames(device, 'float32', [
    {rows: NULL_PARTITION_ROWS, expected: NULL_PARTITION_RESULTS}
  ]);
});

it('rejects wrapped offset indices even when they would select another finite observation', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await checkWindowFrames(
    device,
    'float32',
    [
      {
        rows: [
          {partitionId: 1, timestamp: 0, value: 10},
          {partitionId: 1, timestamp: 1, value: 20}
        ],
        lagOffset: 0xffffffff,
        leadOffset: 0xffffffff,
        expected: [
          [1, null, null, 10],
          [2, null, null, 30]
        ]
      }
    ],
    {withParameters: true}
  );
});

it('uses radix order and carries a peer and partition across the segmented scan block boundary', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rows = Array.from({length: 300}, (_, index) => ({
    partitionId: index === 100 ? 0 : index % 53 === 0 ? 9 : 7,
    timestamp: index === 296 ? -1 : index === 199 ? 1 : 0,
    value: index % 7 === 0 ? null : (index % 13) - 6
  }));
  await checkWindowFrames(device, 'float32', [{rows}]);
});

it('publishes exact once-rounded totals, including recovery from signed overflow', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await checkWindowFrames(device, 'float32', [{rows: EXACT_TOTAL_ROWS}]);
});

it('publishes a singleton value and then handles the count-only empty route', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await checkWindowFrames(device, 'uint32x2', [
    {
      rows: [{partitionId: 1, timestamp: MAXIMUM_INT64, value: 1}],
      expected: [[1, null, null, 1]]
    }
  ]);
  await checkWindowFrames(device, 'float32', [{rows: []}]);
});
