// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/api';
import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import * as arrow from 'apache-arrow';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  PartitionedTableScan,
  type PartitionedTableScanOutput,
  type PartitionedTableScanProps
} from '../../../src/geospatial-analysis/partitioned-table/index';
import {
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  EXPECTED_FILTERED_AGGREGATES,
  EXPECTED_FILTERED_ROWS,
  EXPECTED_FULL_AGGREGATES,
  FIXTURE,
  FIXTURE_QUERY,
  makePartitionedFixture,
  makeScanBatch
} from './partitioned-table-reference';

type FixtureOutput = PartitionedTableScanOutput<{measurement: 'float32'}>;

async function reduceFixture(device: Device, uploaded: FixtureOutput) {
  const graph = new GPUCommandGraph(device);
  const values = graph.importGPUVector('measurement', uploaded.columns.measurement);
  const validity = graph.importGPUVector('validity', uploaded.validity.measurement);
  const sourceRows = graph.importGPUVector('file-rows', uploaded.sourceRows);
  const chunkLengths = uploaded.chunks.map(chunk => chunk.rowCount);
  expect(values.data.map(chunk => chunk.length)).toEqual(chunkLengths);
  expect(validity.data.map(chunk => chunk.length)).toEqual(chunkLengths);
  expect(sourceRows.data.map(chunk => chunk.length)).toEqual(chunkLengths);

  const countBuffer = createOutputBuffer(device, 1);
  const sumBuffer = createOutputBuffer(device, 1);
  const extentBuffer = createOutputBuffer(device, 2);
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    graph.add(
      new GPUReduction({
        id: 'valid-count',
        input: validity,
        operation: 'sum',
        output: importGraphBuffer(graph, 'valid-count-output', countBuffer, 'uint32', 1)
      })
    );
    graph.add(
      new GPUReduction({
        id: 'sum',
        input: values,
        mask: validity,
        operation: 'sum',
        output: importGraphBuffer(graph, 'sum-output', sumBuffer, 'float32', 1)
      })
    );
    graph.add(
      new GPUReduction({
        id: 'extent',
        input: values,
        mask: validity,
        operation: 'extent',
        output: importGraphBuffer(graph, 'extent-output', extentBuffer, 'float32', 2)
      })
    );
    compiled = graph.compile();
    submitGraph(device, compiled);
    const [[validCount], [sum], [minimum, maximum]] = await Promise.all([
      readUint32(countBuffer, 1),
      readFloat32(sumBuffer, 1),
      readFloat32(extentBuffer, 2)
    ]);
    return {rowCount: uploaded.rowCount, validCount, sum, minimum, maximum};
  } finally {
    compiled?.destroy();
    countBuffer.destroy();
    sumBuffer.destroy();
    extentBuffer.destroy();
  }
}

async function readFixtureRows(uploaded: FixtureOutput) {
  const rows: [string, number, number | null][] = [];
  for (const [chunkIndex, chunk] of uploaded.chunks.entries()) {
    expect(chunk.rowOffset).toBe(rows.length);
    const rowData = uploaded.sourceRows.data[chunkIndex];
    const validityData = uploaded.validity.measurement.data[chunkIndex];
    const valueData = uploaded.columns.measurement.data[chunkIndex];
    const [rowBytes, validityBytes, valueBytes] = await Promise.all([
      rowData.buffer.readAsync(rowData.byteOffset, chunk.rowCount * 8),
      validityData.buffer.readAsync(validityData.byteOffset, chunk.rowCount * 4),
      valueData.buffer.readAsync(valueData.byteOffset, chunk.rowCount * 4)
    ]);
    const rowView = new DataView(rowBytes.buffer, rowBytes.byteOffset, rowBytes.byteLength);
    const validityView = new DataView(
      validityBytes.buffer,
      validityBytes.byteOffset,
      validityBytes.byteLength
    );
    const valueView = new DataView(valueBytes.buffer, valueBytes.byteOffset, valueBytes.byteLength);
    for (let index = 0; index < chunk.rowCount; index++) {
      const row =
        rowView.getUint32(index * 8, true) + rowView.getUint32(index * 8 + 4, true) * 0x100000000;
      const valid = validityView.getUint32(index * 4, true);
      expect([0, 1]).toContain(valid);
      rows.push([chunk.datasetFileId, row, valid ? valueView.getFloat32(index * 4, true) : null]);
    }
  }
  return rows;
}

it('scans original Parquet partitions into chunk reductions in provider order', async context => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device, context);
  const fixture = await makePartitionedFixture();
  const observedLengths: number[] = [];
  const provider: PartitionedTableScanProps['source'] = {
    async *scan(options) {
      yield fixture.emptyBatch;
      for await (const batch of fixture.source.scan(options)) {
        if (batch.numRows) {
          expect(batch).toBeInstanceOf(arrow.RecordBatch);
          expect(batch.metadata.has('loaders.gl.parquetProvenance')).toBe(true);
          observedLengths.push(batch.numRows);
        }
        yield batch;
        yield fixture.emptyBatch;
      }
    }
  };
  try {
    const full = await new PartitionedTableScan({
      source: provider,
      columns: {measurement: 'float32'},
      query: {batchSize: 2}
    }).upload(device);
    try {
      expect(full.sourceIdentityScope).toBe('scan-local');
      expect(full.chunks.map(chunk => chunk.rowCount)).toEqual(observedLengths);
      expect(full.chunks.find(chunk => chunk.datasetFileId === 'partition-pruned')).toMatchObject({
        partitions: {region: null}
      });
      expect(await reduceFixture(device, full)).toEqual(EXPECTED_FULL_AGGREGATES);
      expect(await readFixtureRows(full)).toEqual(
        FIXTURE.flatMap(fragment =>
          fragment.rows.map((row, index) => [fragment.id, index, row.measurement])
        )
      );
    } finally {
      full.destroy();
    }

    const before = fixture.source.getTelemetry();
    observedLengths.length = 0;
    const filtered = await new PartitionedTableScan({
      source: provider,
      columns: {measurement: 'float32'},
      query: FIXTURE_QUERY
    }).upload(device);
    try {
      expect(filtered.chunks.length).toBeGreaterThan(3);
      expect(filtered.chunks.map(chunk => chunk.rowCount)).toEqual(observedLengths);
      expect(new Set(filtered.chunks.map(chunk => chunk.rowCount)).size).toBeGreaterThan(1);
      expect([
        ...new Map(filtered.chunks.map(chunk => [chunk.datasetFileIndex, chunk.partitions]))
      ]).toEqual([
        [0, {region: 'keep'}],
        [3, undefined],
        [4, {region: 'keep'}]
      ]);
      expect(await reduceFixture(device, filtered)).toEqual(EXPECTED_FILTERED_AGGREGATES);
      expect(await readFixtureRows(filtered)).toEqual(EXPECTED_FILTERED_ROWS);
      expect(fixture.queries[1]).toMatchObject({
        bbox: [0, 0, 10, 10],
        partitions: {region: ['keep', 'also-kept']}
      });
      const after = fixture.source.getTelemetry();
      expect(after.filesOpened - before.filesOpened).toBe(3);
      expect(after.filesPrunedByBoundingBox - before.filesPrunedByBoundingBox).toBe(1);
      expect(after.filesPrunedByPartitions - before.filesPrunedByPartitions).toBe(1);
    } finally {
      filtered.destroy();
    }
  } finally {
    await fixture.source.close();
  }
}, 30000);

it('retains high file-row words with interleaved empty batches', async context => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device, context);
  const uploaded = await new PartitionedTableScan({
    columns: {measurement: 'float32'},
    source: {
      async *scan() {
        yield makeScanBatch([]);
        yield makeScanBatch([-1, 7], {
          datasetFileId: 'large-file',
          datasetFileIndex: 0,
          rowGroupIndex: 3,
          rowOffset: 0xffffffff,
          rowCount: 2
        });
        yield makeScanBatch([]);
        yield makeScanBatch([null], {
          datasetFileId: 'large-file',
          datasetFileIndex: 0,
          rowGroupIndex: 4,
          rowOffset: 0x200000005,
          rowCount: 1
        });
      }
    }
  }).upload(device);
  try {
    expect(uploaded.chunks.map(chunk => chunk.rowCount)).toEqual([2, 1]);
    expect(await reduceFixture(device, uploaded)).toEqual({
      rowCount: 3,
      validCount: 2,
      sum: 6,
      minimum: -1,
      maximum: 7
    });
    expect(await readFixtureRows(uploaded)).toEqual([
      ['large-file', 0xffffffff, -1],
      ['large-file', 0x100000000, 7],
      ['large-file', 0x200000005, null]
    ]);
  } finally {
    uploaded.destroy();
  }
});
