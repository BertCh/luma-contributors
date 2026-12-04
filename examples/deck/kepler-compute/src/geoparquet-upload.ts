// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {createGPUParquetEncodedPageBatchInputBuffer} from '@luma.gl/graph/gpu-parse';
import {readPackedBuffer} from '@luma-contributors/analysis/analysis-core';
import {
  GPUGeoParquetTable,
  routeGeoParquetFileUpload,
  type GeoParquetFileRowGroup
} from '@luma-contributors/analysis/geospatial-analysis';
import * as arrow from 'apache-arrow';
import {
  decodeParquetToArrowTable,
  makeSourceCandidateFromTable,
  openKeplerParquetSource
} from './remote-source-loader';
import type {SourceCandidate} from './source-workspace-panel';

type GeoParquetPublication = {
  table: arrow.Table;
  route: 'preview' | 'gpu' | 'cpu';
  geometryRole?: string;
};

export function resolveKeplerGeoParquetGeometryRole(
  candidate: SourceCandidate,
  geometryRole: string | undefined
): string | undefined {
  return geometryRole && !candidate.parquetSource?.blockedGeometryColumns.has(geometryRole)
    ? geometryRole
    : undefined;
}

/** Stages every certified group before calling the existing Arrow publisher once. */
export async function publishKeplerGeoParquetUpload<Result>(
  device: Device,
  candidate: SourceCandidate,
  geometryRole: string | undefined,
  selectedColumns: readonly string[] | undefined,
  publish: (publication: GeoParquetPublication) => Result,
  isCurrent = candidate.isCurrent
): Promise<Result> {
  const source = candidate.parquetSource;
  geometryRole = resolveKeplerGeoParquetGeometryRole(candidate, geometryRole);
  const geometryColumn = geometryRole && source?.pointGeometryColumns.get(geometryRole);
  const requireCurrent = () => {
    if (!isCurrent() || device.isLost)
      throw new Error('Source changed or device lost during GeoParquet upload');
  };
  requireCurrent();
  if (!source?.bytes || !geometryRole || !geometryColumn) {
    return publish({table: candidate.table, route: 'preview', geometryRole});
  }
  const scalarColumns = (
    selectedColumns ?? candidate.table.schema.fields.map(field => field.name)
  ).filter(name => name !== geometryRole && name !== geometryColumn);

  const prepared = await routeGeoParquetFileUpload(source.bytes, {
    openSource: openKeplerParquetSource,
    geometryColumn,
    geometryKind: 'points',
    scalarColumns,
    async uploadFramed(frame) {
      requireCurrent();
      if (candidate.table.numRows !== frame.rowCount) {
        throw new Error('GeoParquet file row count differs from its preview');
      }
      const batches: arrow.RecordBatch[] = [];
      for (const group of frame.rowGroups) {
        // The GPU certifies the original geometry layout. The map uses the decoded WKB's
        // binary64 coordinates from the preview, including any CRS transform already applied.
        const columns = await readCertifiedGroup(device, group);
        requireCurrent();
        const preview = candidate.table.slice(group.rowOffset, group.rowOffset + group.rowCount);
        let batchOffset = 0;
        for (const batch of preview.batches) {
          const fields = batch.schema.fields;
          const data = arrow.makeData({
            type: new arrow.Struct(fields),
            length: batch.numRows,
            children: fields.map((field, fieldIndex) => {
              const replacement = columns.get(field.name);
              if (!replacement) return batch.getChildAt(fieldIndex)!.data[0];
              if (String(replacement.type) !== String(field.type)) {
                throw new Error(
                  `GeoParquet output type for ${field.name} differs from the preview`
                );
              }
              return replacement.slice(batchOffset, batchOffset + batch.numRows).data[0];
            })
          });
          batches.push(new arrow.RecordBatch(candidate.table.schema, data));
          batchOffset += batch.numRows;
        }
      }
      return {
        table: new arrow.Table(candidate.table.schema, batches),
        route: 'gpu' as const,
        geometryRole
      };
    },
    async uploadFallback(original) {
      requireCurrent();
      const bytes =
        original instanceof Blob ? new Uint8Array(await original.arrayBuffer()) : original;
      const decoded = await decodeParquetToArrowTable(
        bytes,
        candidate.table.schema.metadata.get('geo')
      );
      requireCurrent();
      const fallback = makeSourceCandidateFromTable(decoded, candidate.label, 'parquet', {}, bytes);
      if (
        fallback.table.numRows !== candidate.table.numRows ||
        !fallback.table.getChild(geometryRole)
      ) {
        throw new Error(
          'GeoParquet fallback differs from the selected source rows or geometry role'
        );
      }
      return {table: fallback.table, route: 'cpu' as const, geometryRole};
    }
  });
  requireCurrent();
  return publish(prepared);
}

async function readCertifiedGroup(device: Device, group: GeoParquetFileRowGroup) {
  const graph = new GPUCommandGraph(device);
  const inputBuffer = createGPUParquetEncodedPageBatchInputBuffer(device, group.pageBatch);
  const buffers = [inputBuffer];
  const {rowCount, rowGroupIndex, outputLengths, attributes} = group;
  const fail = () =>
    new Error(
      `GPUGeoParquetTable row group ${rowGroupIndex} did not certify geometry and selected scalar output`
    );
  try {
    const makeOutput = <Format extends 'uint32' | 'float32x2' | 'float32' | 'sint32'>(
      name: string,
      format: Format,
      length: number
    ) => {
      const byteLength = Math.max(1, length) * (format === 'float32x2' ? 8 : 4);
      const usage = Buffer.STORAGE | Buffer.COPY_DST | Buffer.COPY_SRC;
      const buffer = device.createBuffer({id: name, byteLength, usage});
      buffers.push(buffer);
      const handle = graph.importBuffer({id: name, byteLength, usage}, buffer);
      return {buffer, view: graph.createDataView(handle, {format, length})};
    };
    const makeStatus = (name: string) => {
      const status = makeOutput(name, 'uint32', 1);
      status.buffer.write(new Uint32Array([0xffffffff]));
      return status;
    };
    const positions = makeOutput('positions', 'float32x2', outputLengths.positions);
    const offsets = makeOutput('featureOffsets', 'uint32', outputLengths.featureOffsets);
    const geometryValidity = makeOutput('validity', 'uint32', rowCount);
    const sourceRows = makeOutput('sourceFeatureRows', 'uint32', rowCount);
    const complete = makeStatus('complete');
    const invalidCount = makeStatus('invalidCount');
    const layoutInvalid = makeStatus('layoutInvalid');
    const vertexCount = makeStatus('vertexCount');
    const scalarOutputs = Object.entries(attributes).map(([name, format], index) => ({
      name,
      format,
      values: makeOutput(`attribute-${index}-values`, format, rowCount),
      validity: makeOutput(`attribute-${index}-validity`, 'uint32', rowCount),
      complete: makeStatus(`attribute-${index}-complete`)
    }));
    graph.add(
      new GPUGeoParquetTable({
        ...group,
        inputBuffer,
        output: {
          geometry: {
            kind: 'points',
            positionCapacity: positions.view,
            featureOffsets: offsets.view
          },
          sourceFeatureRows: sourceRows.view,
          validity: geometryValidity.view,
          attributes: Object.fromEntries(
            scalarOutputs.map(({name, values, validity, complete: scalarComplete}) => [
              name,
              {values: values.view, validity: validity.view, complete: scalarComplete.view}
            ])
          ),
          status: {
            complete: complete.view,
            invalidCount: invalidCount.view,
            layoutInvalid: layoutInvalid.view,
            vertexCount: vertexCount.view
          }
        }
      })
    );
    const compiled = await graph.compileAsync();
    try {
      const encoder = device.createCommandEncoder({id: 'kepler-geoparquet-upload'});
      try {
        compiled.encode(encoder, {parameters: undefined});
        device.submit(encoder.finish());
      } finally {
        encoder.destroy();
      }
      for (const [status, expected] of [
        [complete, 1],
        [invalidCount, 0],
        [layoutInvalid, 0]
      ] as const) {
        if ((await readPackedBuffer(status.buffer, 0, 'uint32', 1))[0] !== expected) throw fail();
      }
      for (const attribute of scalarOutputs) {
        if ((await readPackedBuffer(attribute.complete.buffer, 0, 'uint32', 1))[0] !== 1)
          throw fail();
      }
      const [liveVertices] = await readPackedBuffer(vertexCount.buffer, 0, 'uint32', 1);
      if (liveVertices > outputLengths.positions) throw fail();
      const featureOffsets = await readPackedBuffer(
        offsets.buffer,
        0,
        'uint32',
        outputLengths.featureOffsets
      );
      if (featureOffsets[0] !== 0 || featureOffsets[rowCount] !== liveVertices) throw fail();
      const validity = await readPackedBuffer(geometryValidity.buffer, 0, 'uint32', rowCount);
      const rows = await readPackedBuffer(sourceRows.buffer, 0, 'uint32', rowCount);
      for (let row = 0; row < rowCount; row++) {
        const valid = validity[row];
        const start = featureOffsets[row];
        const end = featureOffsets[row + 1];
        if (
          rows[row] !== row ||
          end < start ||
          end > liveVertices ||
          end - start > 1 ||
          valid > 1 ||
          (!valid && end !== start)
        ) {
          throw fail();
        }
      }
      const columns = new Map<string, arrow.Vector>();
      for (const attribute of scalarOutputs) {
        const validity = await readPackedBuffer(attribute.validity.buffer, 0, 'uint32', rowCount);
        const values = await readPackedBuffer(
          attribute.values.buffer,
          0,
          attribute.format === 'sint32' ? 'uint32' : 'float32',
          rowCount
        );
        const signed = attribute.format === 'sint32';
        const column = Array.from(values, (value, row) => {
          if (validity[row] > 1) throw fail();
          return validity[row] ? (signed ? value | 0 : value) : null;
        });
        columns.set(
          attribute.name,
          signed
            ? arrow.vectorFromArray(column, new arrow.Int32())
            : arrow.vectorFromArray(column, new arrow.Float32())
        );
      }
      return columns;
    } finally {
      compiled.destroy();
    }
  } finally {
    for (const buffer of buffers) buffer.destroy();
  }
}
