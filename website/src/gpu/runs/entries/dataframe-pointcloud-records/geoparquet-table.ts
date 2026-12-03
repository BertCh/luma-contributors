// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUGeoParquetTable} from '@luma-contributors/analysis/geospatial-analysis';
import {
  createGPUParquetEncodedPageBatchInputBuffer,
  planGPUParquetEncodedPageBatch,
  type LoadersGLParquetEncodedPageBatch
} from '@luma.gl/graph/gpu-parse';
import {defineOperationRun} from '../../define-run';
import {chooseSticky, createPointIndex, type PointIndex} from '../../pick';
import {parameters} from './geoparquet-table.parameters';

const GEOMETRY_COLUMNS = ['observed', 'aligned'] as const;
const PROBE_REST = [0.5, 0.5] as const;
const GEOMETRY_METADATA = {encoding: 'WKB', geometry_types: ['Point'], crs: null};
const GEO = JSON.stringify({
  version: '1.1.0',
  primary_column: 'observed',
  columns: {observed: GEOMETRY_METADATA, aligned: GEOMETRY_METADATA}
});

const centerLine = (fraction: number) => 0.52 + 0.2 * Math.sin(fraction * 2 * Math.PI);

// Frame nullable PLAIN WKB points as in the GPU spec: V2 RLE definition levels, then BYTE_ARRAY values.
function createPointPageBatch(
  geometryColumn: (typeof GEOMETRY_COLUMNS)[number],
  rowCount: number,
  width: number
): LoadersGLParquetEncodedPageBatch {
  const definitions = new Uint8Array(2 * rowCount);
  const wkbLength = 21;
  const valueStride = 4 + wkbLength;
  const data = new Uint8Array(definitions.length + valueStride * rowCount);
  const writer = new DataView(data.buffer);
  let nonNullValueCount = 0;
  for (let row = 0; row < rowCount; row++) {
    const present = row % 7 !== 3;
    definitions.set([2, Number(present)], row * 2);
    if (!present) continue;
    const fraction = row / (rowCount - 1);
    const x = width * (0.08 + 0.84 * fraction);
    const crossTrack = geometryColumn === 'observed' ? 0.16 * Math.sin(row * 2.4) : 0;
    const offset = definitions.length + nonNullValueCount * valueStride;
    writer.setUint32(offset, wkbLength, true);
    writer.setUint8(offset + 4, 1);
    writer.setUint32(offset + 5, 1, true);
    writer.setFloat64(offset + 9, x, true);
    writer.setFloat64(offset + 17, centerLine(fraction) + crossTrack, true);
    nonNullValueCount++;
  }
  data.set(definitions);
  const valueByteLength = nonNullValueCount * valueStride;
  const byteLength = definitions.length + valueByteLength;
  return {
    shape: 'parquet-encoded-pages',
    rowGroup: {},
    projectedColumns: [geometryColumn],
    filterColumns: [],
    columns: [
      {
        path: [geometryColumn],
        physicalType: 'BYTE_ARRAY',
        maxDefinitionLevel: 1,
        maxRepetitionLevel: 0,
        compression: 'UNCOMPRESSED',
        valueCount: rowCount,
        pages: [
          {
            type: 'data-v2',
            pageOrdinal: 0,
            valueCount: rowCount,
            nonNullValueCount,
            data: data.subarray(0, byteLength),
            encoding: 'PLAIN',
            compression: 'UNCOMPRESSED',
            compressionState: 'decompressed',
            compressedByteLength: byteLength,
            uncompressedByteLength: byteLength,
            definitionLevelEncoding: 'RLE',
            definitionLevels: {byteOffset: 0, byteLength: definitions.length},
            values: {byteOffset: definitions.length, byteLength: valueByteLength}
          }
        ]
      }
    ]
  };
}

export default defineOperationRun({
  parameters,
  rebuildOn: ['geometryColumn', 'rowCount'],
  caption: 'Synthetic survey. Switch WKB columns and hover a decoded point to find its source row.',
  createInputs: ({world}) => ({width: world.width}),
  build(builder, {width}, values) {
    const rowCount = values.rowCount;
    const geometryColumn = GEOMETRY_COLUMNS[values.geometryColumn];
    const pageBatch = planGPUParquetEncodedPageBatch(
      createPointPageBatch(geometryColumn, rowCount, width),
      {requireGPU: true}
    );
    const inputBuffer = builder.own(
      createGPUParquetEncodedPageBatchInputBuffer(builder.device, pageBatch)
    );
    const positions = builder.allocate('decoded-xy', 'float32x2', 2 * rowCount);
    const featureOffsets = builder.allocate('feature-offsets', 'uint32', rowCount + 1);
    const sourceFeatureRows = builder.allocate('source-feature-rows', 'uint32', rowCount);
    const vertexCount = builder.allocate('vertex-count', 'uint32', 1);
    const complete = builder.allocate('complete', 'uint32', 1);
    builder.graph.add(
      new GPUGeoParquetTable({
        pageBatch,
        inputBuffer,
        geo: GEO,
        geometryColumn,
        rowCount,
        output: {
          geometry: {
            kind: 'points',
            positionCapacity: positions.view,
            featureOffsets: featureOffsets.view
          },
          validity: builder.allocate('validity', 'uint32', rowCount).view,
          sourceFeatureRows: sourceFeatureRows.view,
          status: {
            complete: complete.view,
            invalidCount: builder.allocate('invalid-count', 'uint32', 1).view,
            layoutInvalid: builder.allocate('layout-invalid', 'uint32', 1).view,
            vertexCount: vertexCount.view
          }
        }
      })
    );
    const centerSegments = Float32Array.from(
      Array.from({length: 32}, (_, segment) => {
        const start = segment / 32;
        const end = (segment + 1) / 32;
        return [
          width * (0.08 + 0.84 * start),
          centerLine(start),
          width * (0.08 + 0.84 * end),
          centerLine(end)
        ];
      }).flat()
    );
    const center = builder.upload('survey-centerline', 'float32x4', centerSegments);
    const probe = {
      coordinates: null as ArrayLike<number> | null,
      index: null as PointIndex | null,
      previous: -1
    };
    return {
      outputs: {center, positions, featureOffsets, sourceFeatureRows, vertexCount, complete, probe}
    };
  },
  interaction: {
    kind: 'probe',
    hint: 'inspect source row',
    rest: PROBE_REST,
    resolve(pointer, {outputs, peek, values}) {
      const coordinates = peek(outputs.positions);
      const offsets = peek(outputs.featureOffsets);
      const sourceRows = peek(outputs.sourceFeatureRows);
      const count = peek(outputs.vertexCount)?.[0];
      const complete = peek(outputs.complete)?.[0];
      if (complete !== 1 || !coordinates || !offsets || !sourceRows || !count) return {};
      const {probe} = outputs;
      if (probe.coordinates !== coordinates) {
        probe.coordinates = coordinates;
        probe.index = createPointIndex(coordinates, count);
        probe.previous = -1;
      }
      if (!probe.index) return {};
      const atRest = pointer.unitX === PROBE_REST[0] && pointer.unitY === PROBE_REST[1];
      const vertex = chooseSticky(probe.index, pointer.x, pointer.y, atRest ? -1 : probe.previous);
      probe.previous = vertex;
      const row = offsets.findIndex(
        (offset, index) =>
          index < offsets.length - 1 && offset <= vertex && offsets[index + 1] > vertex
      );
      if (row < 0) return {};
      return {
        glyphs: [
          {shape: 'ring', at: [coordinates[2 * vertex], coordinates[2 * vertex + 1]], radius: 0.025}
        ],
        readout: `${GEOMETRY_COLUMNS[values.geometryColumn]} · row ${sourceRows[row]} · ${count}/${values.rowCount} points`
      };
    }
  },
  async afterRun({outputs}) {
    const bytes = await outputs.vertexCount.buffer.readAsync(0, 4);
    return {
      positions: outputs.positions,
      count: new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength).getUint32(0, true)
    };
  },
  draw: ({outputs, extra}) => [
    {layer: 'lines', context: true, segments: outputs.center, radius: 1},
    {
      layer: 'dots',
      positions: outputs.positions,
      count: extra?.positions === outputs.positions ? extra.count : 0,
      radius: 9.5
    }
  ]
});
