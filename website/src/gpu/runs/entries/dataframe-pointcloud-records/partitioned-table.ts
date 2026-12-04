// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  ParquetDatasetSource,
  ParquetWriter,
  type ParquetDatasetFile
} from '@loaders.gl/tables/parquet/bundled';
import {PartitionedTableScan} from '@luma-contributors/analysis/geospatial-analysis';
import {Field, Float32, Schema, Table, vectorFromArray} from 'apache-arrow';
import {defineOperationRun} from '../../define-run';
import {chooseSticky, createPointIndex} from '../../pick';
import {parameters} from './partitioned-table.parameters';

type FixtureFile = {
  id: string;
  bbox?: ParquetDatasetFile['bbox'];
  region?: string | null;
  measurements: readonly (number | null)[];
};

// Provider order differs from file ID order. The fourth descriptor has no pruning metadata.
const FIXTURE: readonly FixtureFile[] = [
  {id: 'west', bbox: [0, 0, 4, 4], region: 'keep', measurements: [4, null, -2, 8, 6]},
  {id: 'east', bbox: [20, 0, 22, 4], region: 'keep', measurements: [9, 6, 3, 1]},
  {id: 'null-region', bbox: [0, 0, 4, 4], region: null, measurements: [3, 1, 7]},
  {id: 'unknown', measurements: [16, -12, 0, 3]},
  {id: 'edge', bbox: [10, 2, 20, 3], region: 'keep', measurements: [0.5, 32, 6, 5]}
];
const MEASUREMENT_SCHEMA = new Schema([new Field('measurement', new Float32(), true)]);

async function encodeFixture(): Promise<ParquetDatasetFile[]> {
  return Promise.all(
    FIXTURE.map(async ({id, bbox, region, measurements}) => {
      const table = new Table(MEASUREMENT_SCHEMA, {
        measurement: vectorFromArray([...measurements], new Float32())
      });
      const bytes = await ParquetWriter.encode(table, {
        parquet: {rowGroupSize: 5, useDataPageV2: true, dictionary: false}
      });
      return {
        id,
        bbox,
        partitions: region === undefined ? undefined : {region},
        data: new Blob([bytes])
      };
    })
  );
}

export default defineOperationRun({
  parameters,
  caption:
    'Synthetic Parquet files in provider order, one column per file. Colors mark uploaded batches. bbox moves the scan’s east edge.',
  async createInputs({world, pixelRows = 320}) {
    const files = await encodeFixture();
    const rowOffsets = new Map<string, number>();
    const rows: {file: string; fileRow: number}[] = [];
    const positions: number[] = [];
    for (const [fileIndex, {id, measurements}] of FIXTURE.entries()) {
      rowOffsets.set(id, rows.length);
      for (let fileRow = 0; fileRow < measurements.length; fileRow++) {
        positions.push(world.width * (0.13 + 0.185 * fileIndex), 0.78 - 0.14 * fileRow);
        rows.push({file: id, fileRow});
      }
    }
    return {
      files,
      rowOffsets,
      rows,
      positions: Float32Array.from(positions),
      index: createPointIndex(positions),
      radius: Math.max(3, Math.min(22, pixelRows * 0.038, pixelRows * world.width * 0.06))
    };
  },
  build(builder, inputs, values) {
    return {
      outputs: {
        positions: builder.upload('original-file-rows', 'float32x2', inputs.positions),
        query: {
          bbox: [0, 0, values.bbox, 10],
          partitions: {region: 'keep'},
          batchSize: values.batchSize
        } as const,
        probe: {previous: -1}
      }
    };
  },
  async afterRun({device, inputs, outputs, upload}) {
    const source = new ParquetDatasetSource(inputs.files, {core: {worker: false}});
    try {
      const table = await new PartitionedTableScan({
        source,
        columns: {measurement: 'float32'},
        query: outputs.query
      }).upload(device);
      try {
        const positions = new Float32Array(table.rowCount * 2);
        const batches = new Uint32Array(table.rowCount);
        const published = new Map<number, {batch: number; measurement: number | null}>();
        for (const [batchIndex, chunk] of table.chunks.entries()) {
          const rows = table.sourceRows.data[batchIndex];
          const validity = table.validity.measurement.data[batchIndex];
          const values = table.columns.measurement.data[batchIndex];
          const [rowBytes, validityBytes, valueBytes] = await Promise.all([
            rows.buffer.readAsync(rows.byteOffset, chunk.rowCount * 8),
            validity.buffer.readAsync(validity.byteOffset, chunk.rowCount * 4),
            values.buffer.readAsync(values.byteOffset, chunk.rowCount * 4)
          ]);
          const rowWords = new DataView(rowBytes.buffer, rowBytes.byteOffset, rowBytes.byteLength);
          const validityWords = new DataView(
            validityBytes.buffer,
            validityBytes.byteOffset,
            validityBytes.byteLength
          );
          const measurements = new DataView(
            valueBytes.buffer,
            valueBytes.byteOffset,
            valueBytes.byteLength
          );
          const fileOffset = inputs.rowOffsets.get(chunk.datasetFileId);
          if (fileOffset === undefined)
            throw new Error(`Unexpected demo file ${chunk.datasetFileId}`);
          for (let row = 0; row < chunk.rowCount; row++) {
            const fileRow =
              rowWords.getUint32(row * 8, true) + rowWords.getUint32(row * 8 + 4, true) * 2 ** 32;
            const sourceIndex = fileOffset + fileRow;
            const outputIndex = chunk.rowOffset + row;
            positions[2 * outputIndex] = inputs.positions[2 * sourceIndex];
            positions[2 * outputIndex + 1] = inputs.positions[2 * sourceIndex + 1];
            batches[outputIndex] = batchIndex;
            published.set(sourceIndex, {
              batch: batchIndex + 1,
              measurement: validityWords.getUint32(row * 4, true)
                ? measurements.getFloat32(row * 4, true)
                : null
            });
          }
        }
        return {
          published,
          positions: upload('uploaded-file-rows', 'float32x2', positions),
          batches: upload('uploaded-batches', 'uint32', batches)
        };
      } finally {
        table.destroy();
      }
    } finally {
      await source.close();
    }
  },
  interaction: {
    kind: 'probe',
    hint: 'inspect source row',
    rest: [0.13, 0.36],
    resolveAfterRun: true,
    resolve(pointer, {inputs, outputs, extra}) {
      const row = chooseSticky(inputs.index, pointer.x, pointer.y, outputs.probe.previous);
      outputs.probe.previous = row;
      const {file, fileRow} = inputs.rows[row];
      const selected = extra?.published.get(row);
      const detail = selected
        ? `batch ${selected.batch}, ${selected.measurement ?? 'null'}`
        : 'outside scan';
      const at = [inputs.positions[2 * row], inputs.positions[2 * row + 1]] as const;
      return {
        glyphs: [{shape: 'ring', at, radius: 0.053}],
        spotlight: {at, radius: 0.17},
        readout: `${file} row ${fileRow} · ${extra ? detail : 'scanning'}`
      };
    }
  },
  draw: ({inputs, outputs, extra}) => [
    {layer: 'dots', positions: outputs.positions, context: true, radius: inputs.radius},
    ...(extra
      ? [
          {
            layer: 'dots' as const,
            positions: extra.positions,
            values: extra.batches,
            ramp: 'categorical' as const,
            radius: inputs.radius
          }
        ]
      : [])
  ]
});
