// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import * as arrow from 'apache-arrow';
import {Buffer, luma, type Device} from '@luma.gl/core';
import {webgpuAdapter} from '@luma.gl/core/webgpu';
import {
  GPUCommandGraph,
  type GPUGraphBufferHandle as GraphBufferHandle,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {afterAll, beforeAll, expect, it, vi} from 'vitest';
import {
  createGeoParquetPointGeometryView,
  exportGeoArrowResult
} from '../../../src/geospatial-analysis/index';
import {
  materializeGPUGeoArrowGeometryPort,
  prepareGeoArrowGeometryPort,
  uploadGeoArrowGeometryPort
} from '../../../src/geospatial-analysis/geoarrow-ports/index';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  LINE_TYPE,
  ORIGIN,
  POINT_TYPE,
  POLYGON_ROWS,
  SOURCE_ROWS,
  geometryTable,
  readReferenceRows,
  slicedMultipolygonFixture
} from './geoarrow-port-reference';

let testDevice: Device | undefined;

beforeAll(async () => {
  testDevice = await luma.createDevice({
    id: 'geoarrow-ports-test-device',
    type: 'webgpu',
    adapters: [webgpuAdapter],
    featureLevel: 'core-max',
    debug: true
  });
});

afterAll(() => testDevice?.destroy());

it('exports declared single families from the GeoParquet grouped resident views', async () => {
  const device = testDevice;
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const buffers = new Map<GraphBufferHandle, Buffer>();
  function view<Format extends 'float32x2' | 'uint32'>(
    id: string,
    format: Format,
    data: Float32Array | Uint32Array
  ): GraphDataView<Format> {
    const buffer = graph.device.createBuffer({
      data,
      usage: Buffer.STORAGE | Buffer.COPY_SRC | Buffer.COPY_DST
    });
    const handle = graph.importBuffer(
      {id, byteLength: buffer.byteLength, usage: buffer.usage},
      buffer
    );
    buffers.set(handle, buffer);
    return graph.createDataView(handle, {
      format,
      length: data.length / (format === 'float32x2' ? 2 : 1)
    });
  }
  try {
    const featureOffsets = view('features', 'uint32', Uint32Array.of(0, 1, 1, 1));
    const validity = view('validity', 'uint32', Uint32Array.of(1, 1, 0));
    const point = createGeoParquetPointGeometryView(
      graph,
      {
        kind: 'points',
        positionCapacity: view('point-positions', 'float32x2', Float32Array.of(3, 4, 99, 98)),
        featureOffsets
      },
      1
    );
    const line = {
      kind: 'lines' as const,
      positions: view('line-positions', 'float32x2', Float32Array.of(3, 4, 5, 6)),
      featureOffsets,
      lineOffsets: view('lines', 'uint32', Uint32Array.of(0, 2))
    };
    for (const [geometry, encoding, expected] of [
      [point, 'geoarrow.point', [[3, 4], [NaN, NaN], null]],
      [
        line,
        'geoarrow.linestring',
        [
          [
            [3, 4],
            [5, 6]
          ],
          [],
          null
        ]
      ]
    ] as const) {
      const output = await materializeGPUGeoArrowGeometryPort(
        {geometry, encoding, validity},
        {
          resolveBuffer: handle => buffers.get(handle)
        }
      );
      const bytes = await exportGeoArrowResult(output.table, {
        format: 'arrow',
        sourceDatasetIds: ['native-geoparquet'],
        computationRecord: {id: 'port-export', runId: 'test'}
      });
      const written = arrow.tableFromIPC(new Uint8Array(bytes));
      expect(written.schema.fields[0].metadata.get('ARROW:extension:name')).toBe(encoding);
      expect(readReferenceRows(written)).toEqual(expected);
    }
  } finally {
    for (const buffer of buffers.values()) buffer.destroy();
  }
});

it('allows concurrent materializers to read one direct-mapped WebGPU buffer', async () => {
  const device = testDevice;
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const buffer = device.createBuffer({byteLength: 16, usage: Buffer.MAP_READ | Buffer.COPY_DST});
  try {
    buffer.write(Float32Array.of(1, 2, 3, 4));
    const handle = graph.importBuffer(
      {id: 'direct-points', byteLength: 16, usage: buffer.usage},
      buffer
    );
    const outputs = await Promise.all(
      [0, 8].map(byteOffset =>
        materializeGPUGeoArrowGeometryPort(
          {
            geometry: {
              kind: 'points',
              positions: graph.createDataView(handle, {format: 'float32x2', length: 1, byteOffset})
            }
          },
          {resolveBuffer: () => buffer}
        )
      )
    );
    expect(outputs.map(output => readReferenceRows(output.table))).toEqual([[[1, 2]], [[3, 4]]]);
  } finally {
    buffer.destroy();
  }
});

it('copies native multipolygons on device and materializes the current live hierarchy from padded GPU outputs', async () => {
  const device = testDevice;
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const input = prepareGeoArrowGeometryPort(slicedMultipolygonFixture(), {
    localOrigin: ORIGIN,
    sourceRowOffset: 42,
    sourceIds: Uint32Array.of(91, 43, 50, 23)
  });
  const upload = uploadGeoArrowGeometryPort(graph, input);
  const residentBuffers = new Map<GraphBufferHandle, Buffer>();
  const allocated: Buffer[] = [];

  try {
    if (upload.geometry.kind !== 'polygons') throw new Error('Expected polygon geometry port');
    const encoder = device.createCommandEncoder();
    const copy = <Format extends 'uint32' | 'float32x2'>(
      name: string,
      source: GraphDataView<Format>
    ): GraphDataView<Format> => {
      const wordCount = source.rowByteLength / 4;
      const padding = wordCount * 4;
      const capacity = source.length + 2;
      const words = new Uint32Array((capacity + 1) * wordCount).fill(0xffffffff);
      const destination = device.createBuffer({
        data: words,
        usage: Buffer.COPY_DST | Buffer.COPY_SRC | Buffer.STORAGE
      });
      allocated.push(destination);
      const handle = graph.importBuffer(
        {
          id: 'copied-' + name,
          byteLength: destination.byteLength,
          usage: destination.usage
        },
        destination
      );
      residentBuffers.set(handle, destination);
      const sourceBuffer = upload.buffers.get(source.buffer);
      if (!sourceBuffer) throw new Error('Missing uploaded buffer ' + name);
      encoder.copyBufferToBuffer({
        sourceBuffer,
        destinationBuffer: destination,
        sourceOffset: source.byteOffset,
        destinationOffset: padding,
        size: source.length * source.rowByteLength
      });
      return graph.createDataView(handle, {
        format: source.format,
        byteOffset: padding,
        length: capacity
      });
    };

    const copied = {
      geometry: {
        kind: 'polygons' as const,
        positions: copy('positions', upload.geometry.positions),
        featureOffsets: copy('features', upload.geometry.featureOffsets),
        polygonOffsets: copy('polygons', upload.geometry.polygonOffsets),
        ringOffsets: copy('rings', upload.geometry.ringOffsets),
        sourceIds: copy('sourceIds', upload.geometry.sourceIds!)
      },
      validity: copy('validity', upload.validity),
      sourceFeatureRows: copy('sourceFeatureRows', upload.sourceFeatureRows),
      frame: upload.frame
    };

    const statusBuffer = device.createBuffer({
      data: Uint32Array.of(0xffffffff, 4, 18, 4, 1, 6, 0, 1),
      usage: Buffer.COPY_DST | Buffer.COPY_SRC | Buffer.STORAGE
    });
    allocated.push(statusBuffer);
    const statusHandle = graph.importBuffer(
      {
        id: 'resident-status',
        byteLength: statusBuffer.byteLength,
        usage: statusBuffer.usage
      },
      statusBuffer
    );
    residentBuffers.set(statusHandle, statusBuffer);
    const statusWord = (word: number) =>
      graph.createDataView(statusHandle, {
        format: 'uint32',
        byteOffset: word * 4,
        length: 1
      });
    const status = {
      count: statusWord(1),
      vertexCount: statusWord(2),
      ringCount: statusWord(3),
      overflow: statusWord(4),
      requiredCount: statusWord(5),
      complete: statusWord(6),
      candidateOverflow: statusWord(7)
    };

    device.submit(encoder.finish());
    const options = {resolveBuffer: (handle: GraphBufferHandle) => residentBuffers.get(handle)};
    const first = await materializeGPUGeoArrowGeometryPort({...copied, status}, options);
    expect(readReferenceRows(first.table)).toEqual(POLYGON_ROWS);
    expect(Array.from(first.table.getChild('sourceFeatureRows')!)).toEqual(SOURCE_ROWS);
    expect(Array.from(first.table.getChild('sourceIds')!)).toEqual([91, 43, 50, 23]);
    expect(first.status).toEqual({
      count: 4,
      vertexCount: 18,
      ringCount: 4,
      overflow: 1,
      requiredCount: 6,
      complete: 0,
      candidateOverflow: 1
    });

    // The remainder stays populated. A new submission's status defines the active range.
    statusBuffer.write(Uint32Array.of(1, 14, 3, 0, 1, 1, 0), 4);
    const readPositions = vi.spyOn(
      residentBuffers.get(copied.geometry.positions.buffer)!,
      'mapAndReadAsync'
    );
    const second = await materializeGPUGeoArrowGeometryPort({...copied, status}, options);
    expect(readPositions.mock.calls.map(([, offset, length]) => [offset, length])).toEqual([
      [copied.geometry.positions.byteOffset, 112]
    ]);
    expect(readReferenceRows(second.table)).toEqual(POLYGON_ROWS.slice(0, 1));
    expect(Array.from(second.table.getChild('sourceFeatureRows')!)).toEqual([42]);
    expect(second.status).toEqual({
      count: 1,
      vertexCount: 14,
      ringCount: 3,
      overflow: 0,
      requiredCount: 1,
      complete: 1,
      candidateOverflow: 0
    });

    statusBuffer.write(Uint32Array.of(0, 0, 0, 0, 0, 1, 0), 4);
    const empty = await materializeGPUGeoArrowGeometryPort(
      {...copied, status},
      {
        resolveBuffer(handle) {
          if (handle === copied.geometry.positions.buffer)
            throw new Error('Empty result read positions');
          return residentBuffers.get(handle);
        }
      }
    );
    expect(empty.table.numRows).toBe(0);
    readPositions.mockRestore();
  } finally {
    for (const buffer of allocated) buffer.destroy();
    upload.destroy();
  }
});

it('captures inherited GPU status once and reads only the retained point', async () => {
  const device = testDevice;
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const column = arrow.vectorFromArray(
    [
      [1, 2],
      [3, 4]
    ],
    POINT_TYPE
  );
  const input = prepareGeoArrowGeometryPort(geometryTable('geoarrow.point', [column]));
  const upload = uploadGeoArrowGeometryPort(graph, input);
  const statusBuffer = device.createBuffer({
    data: Uint32Array.of(1, 1),
    usage: Buffer.STORAGE | Buffer.COPY_SRC | Buffer.COPY_DST
  });
  try {
    const handle = graph.importBuffer(
      {
        id: 'getter-status',
        byteLength: statusBuffer.byteLength,
        usage: statusBuffer.usage
      },
      statusBuffer
    );
    const countView = graph.createDataView(handle, {format: 'uint32', length: 1});
    const overflowView = graph.createDataView(handle, {format: 'uint32', length: 1, byteOffset: 4});
    let countReads = 0;
    let overflowReads = 0;
    const status = new (class {
      get count() {
        countReads++;
        return countView;
      }
      get overflow() {
        overflowReads++;
        return overflowView;
      }
    })();
    const result = await materializeGPUGeoArrowGeometryPort(
      {...upload, status},
      {
        resolveBuffer: resource =>
          resource === handle ? statusBuffer : upload.buffers.get(resource)
      }
    );
    expect(readReferenceRows(result.table)).toEqual([[1, 2]]);
    expect(result.status).toEqual({count: 1, overflow: 1});
    expect([countReads, overflowReads]).toEqual([1, 1]);
  } finally {
    statusBuffer.destroy();
    upload.destroy();
  }
});

it('recovers from a later graph resource collision and snapshots upload metadata', async () => {
  const device = testDevice;
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const existing = graph.importBuffer({id: 'roads-validity', byteLength: 4, usage: Buffer.STORAGE});
  graph.importBuffer({id: 'roads-validity-1', byteLength: 4, usage: Buffer.STORAGE});
  const column = arrow.vectorFromArray([[ORIGIN[0] + 2, ORIGIN[1] + 3]], POINT_TYPE);
  const input = prepareGeoArrowGeometryPort(geometryTable('geoarrow.point', [column]), {
    localOrigin: ORIGIN
  });
  const first = uploadGeoArrowGeometryPort(graph, input, 'roads');
  try {
    expect(first.validity.buffer).not.toBe(existing);
    const retry = uploadGeoArrowGeometryPort(graph, input, 'roads');
    try {
      expect(retry.geometry.positions.buffer.id).not.toBe(first.geometry.positions.buffer.id);
      expect(retry.validity.buffer.id).not.toBe(first.validity.buffer.id);
      input.frame.localOrigin = [0, 0];
      input.precision.maximumLocalError = 25;
      const result = await materializeGPUGeoArrowGeometryPort(first, {
        resolveBuffer: handle => first.buffers.get(handle)
      });
      expect(readReferenceRows(result.table)).toEqual([[ORIGIN[0] + 2, ORIGIN[1] + 3]]);
      expect(result.frame?.localOrigin).toEqual(ORIGIN);
      expect(result.precision?.maximumLocalError).toBe(0);
    } finally {
      retry.destroy();
    }
  } finally {
    first.destroy();
  }
});

it('round trips a null and an empty LineString with zero logical resident vertices', async () => {
  const device = testDevice;
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const statusKey = 'luma-contributors:geometry-status';
  const evidence = {count: 2, requiredCount: 3, overflow: 1, complete: 0};
  const table = geometryTable(
    'geoarrow.linestring',
    [arrow.vectorFromArray([null, []], LINE_TYPE)],
    '{}',
    new Map([[statusKey, JSON.stringify(evidence)]])
  );
  const upload = uploadGeoArrowGeometryPort(graph, prepareGeoArrowGeometryPort(table));
  try {
    expect(upload.geometry.kind).toBe('lines');
    expect(upload.geometry.positions.length).toBe(0);
    const result = await materializeGPUGeoArrowGeometryPort(upload, {
      resolveBuffer(handle) {
        if (handle === upload.geometry.positions.buffer)
          throw new Error('Empty positions were read');
        return upload.buffers.get(handle);
      }
    });
    expect(readReferenceRows(result.table)).toEqual([null, []]);
    expect(result.status).toEqual(evidence);
    expect(JSON.parse(result.table.schema.metadata.get(statusKey)!)).toEqual(evidence);
  } finally {
    upload.destroy();
  }
});
