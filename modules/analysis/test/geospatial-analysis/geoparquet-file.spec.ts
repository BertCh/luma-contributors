// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {luma, type Buffer, type Device} from '@luma.gl/core';
import {webgpuAdapter} from '@luma.gl/core/webgpu';
import {GPUCommandGraph} from '@luma.gl/graph/api';
import {
  createGPUParquetEncodedPageBatchInputBuffer,
  GPUParquetEncodedPageBatchStream,
  planGPUParquetEncodedPageBatch
} from '@luma.gl/graph/gpu-parse';
import initializeParquetWasm, {readParquet} from 'parquet-wasm/esm';
import parquetWasmUrl from 'parquet-wasm/esm/parquet_wasm_bg.wasm?url';
import {afterAll, beforeAll, expect, it} from 'vitest';
import {importGraphBuffer} from '../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  GPUGeoParquetTable,
  scanGeoParquetRowGroups,
  routeGeoParquetFileUpload,
  type GeoParquetFileRowGroup,
  type GPUGeoParquetTableOutput
} from '../../src/geospatial-analysis/geoparquet-table/index';
import {
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../utils/require-test-device';
import {
  decodeGeoParquetReference,
  FILE_GEO,
  makeLegacyGeoParquetFrame,
  makeGeoParquetTestFile,
  openGeoParquetTestSource,
  packGeoParquetGroupReference
} from './geoparquet-file-reference';

let testDevice: Device | undefined;

beforeAll(async () => {
  await initializeParquetWasm({module_or_path: parquetWasmUrl});
  testDevice = await luma.createDevice({
    id: 'geoparquet-file-test-device',
    type: 'webgpu',
    adapters: [webgpuAdapter],
    featureLevel: 'core-max',
    debug: true
  });
});
afterAll(() => testDevice?.destroy());

async function compareGroup(
  device: Device,
  rowGroup: GeoParquetFileRowGroup,
  decoded: ReturnType<typeof decodeGeoParquetReference>
): Promise<Record<string, number[]>> {
  const expected = packGeoParquetGroupReference(
    decoded.rows,
    rowGroup.rowOffset,
    rowGroup.rowCount
  );
  expect(rowGroup.rowCount).toBe(3);
  const graph = new GPUCommandGraph(device);
  const inputBuffer = createGPUParquetEncodedPageBatchInputBuffer(device, rowGroup.pageBatch);
  const buffers = new Map<string, Buffer>();
  try {
    const view = <Format extends 'float32x2' | 'float32' | 'sint32' | 'uint32'>(
      name: string,
      format: Format,
      length: number
    ) => {
      const wordCount = Math.max(1, length) * (format === 'float32x2' ? 2 : 1);
      const buffer = createOutputBuffer(device, wordCount);
      buffer.write(new Uint32Array(wordCount).fill(0x5a5a5a5a));
      buffers.set(name, buffer);
      return importGraphBuffer(graph, name, buffer, format, length);
    };
    const output: GPUGeoParquetTableOutput = {
      geometry: {
        kind: 'points',
        positionCapacity: view('positions', 'float32x2', rowGroup.outputLengths.positions),
        featureOffsets: view('featureOffsets', 'uint32', rowGroup.outputLengths.featureOffsets)
      },
      sourceFeatureRows: view('sourceFeatureRows', 'uint32', 3),
      validity: view('validity', 'uint32', 3),
      attributes: {
        population: {
          values: view('population', 'sint32', 3),
          validity: view('populationValidity', 'uint32', 3),
          complete: view('populationComplete', 'uint32', 1)
        },
        measurement: {
          values: view('measurement', 'float32', 3),
          validity: view('measurementValidity', 'uint32', 3),
          complete: view('measurementComplete', 'uint32', 1)
        }
      },
      status: {
        complete: view('complete', 'uint32', 1),
        invalidCount: view('invalidCount', 'uint32', 1),
        layoutInvalid: view('layoutInvalid', 'uint32', 1),
        vertexCount: view('vertexCount', 'uint32', 1)
      }
    };
    const table = new GPUGeoParquetTable({...rowGroup, inputBuffer, output});
    expect(table.metadata.crs).toEqual(decoded.metadata.crs);
    expect(table.metadata.epoch).toBe(decoded.metadata.epoch);
    graph.add(table);
    const compiled = graph.compile();
    try {
      submitGraph(device, compiled);
      const readWords = (name: string) => readUint32(buffers.get(name)!);
      expect(await readWords('vertexCount')).toEqual([expected.positions.length / 2]);
      expect(await readWords('complete')).toEqual([1]);
      expect(await readWords('invalidCount')).toEqual([0]);
      expect(await readWords('layoutInvalid')).toEqual([0]);
      expect(await readWords('featureOffsets')).toEqual(expected.featureOffsets);
      expect(await readWords('validity')).toEqual(expected.validity);
      expect(await readWords('sourceFeatureRows')).toEqual(expected.sourceFeatureRows);
      const positions = await readFloat32(buffers.get('positions')!, expected.positions.length);
      expect(positions.every(Number.isFinite)).toBe(true);
      expect(positions).toEqual(expected.positions);
      expect(await readWords('populationValidity')).toEqual(expected.populationValidity);
      expect((await readWords('population')).map(value => value | 0)).toEqual(expected.population);
      expect(await readWords('populationComplete')).toEqual([1]);
      expect(await readWords('measurementValidity')).toEqual(expected.measurementValidity);
      const measurement = await readFloat32(buffers.get('measurement')!);
      expect(measurement.every(Number.isFinite)).toBe(true);
      expect(measurement).toEqual(expected.measurement);
      expect(await readWords('measurementComplete')).toEqual([1]);
      const words: Record<string, number[]> = {};
      for (const [name, buffer] of buffers) {
        words[name] = await readUint32(
          buffer,
          name === 'positions' ? expected.positions.length : undefined
        );
      }
      return words;
    } finally {
      compiled.destroy();
    }
  } finally {
    inputBuffer.destroy();
    for (const buffer of buffers.values()) buffer.destroy();
  }
}

it('uploads each complete GeoParquet row group and matches the independently decoded file', async () => {
  const device = testDevice;
  requireTestDevice(device);
  const file = await makeGeoParquetTestFile();
  const decoded = decodeGeoParquetReference(file, readParquet);
  const rowCount = await routeGeoParquetFileUpload(new Blob([file]), {
    openSource: openGeoParquetTestSource,
    scalarColumns: ['population', 'measurement'],
    async uploadFramed(frame) {
      expect(frame.metadata.crs).toEqual(decoded.metadata.crs);
      expect(frame.metadata.epoch).toBe(decoded.metadata.epoch);
      expect(frame.rowGroups.map(group => group.rowOffset)).toEqual([0, 3]);
      for (const rowGroup of frame.rowGroups) {
        const fileWords = await compareGroup(device, rowGroup, decoded);
        const legacyWords = await compareGroup(
          device,
          {
            ...rowGroup,
            geo: FILE_GEO,
            geometryColumn: 'shape',
            pageBatch: planGPUParquetEncodedPageBatch(
              makeLegacyGeoParquetFrame(rowGroup.rowGroupIndex),
              {requireGPU: true}
            ),
            outputLengths: {
              positions: 2,
              featureOffsets: 4,
              lineOffsets: 5,
              polygonOffsets: 5,
              ringOffsets: 11
            }
          },
          decoded
        );
        expect(fileWords).toEqual(legacyWords);
      }
      return frame.rowCount;
    },
    async uploadFallback(_file, reason) {
      throw reason;
    }
  });
  expect(rowCount).toBe(decoded.rows.length);
});

it('reuses the upstream Parquet stream decoder for successive selected point groups', async () => {
  const device = testDevice;
  requireTestDevice(device);
  async function readGroup(firstPoint: readonly [number, number]) {
    const source = openGeoParquetTestSource(new Blob([await makeGeoParquetTestFile({firstPoint})]));
    try {
      for await (const group of scanGeoParquetRowGroups(source, {rowGroups: [0]})) return group;
      throw new Error('Missing point group');
    } finally {
      await source.close();
    }
  }
  const first = await readGroup([1, 2]);
  const second = await readGroup([3, 4]);
  const outputs: Buffer[] = [];
  let builds = 0;
  try {
    const stream = new GPUParquetEncodedPageBatchStream(device, first.pageBatch, {
      slotCount: 1,
      configureGraph({graph, batch}) {
        builds++;
        function view<Format extends 'float32x2' | 'uint32'>(
          name: string,
          format: Format,
          length: number
        ) {
          const buffer = createOutputBuffer(
            graph.device,
            length * (format === 'float32x2' ? 2 : 1)
          );
          outputs.push(buffer);
          return importGraphBuffer(graph, name, buffer, format, length);
        }
        const output: GPUGeoParquetTableOutput = {
          geometry: {
            kind: 'points',
            positionCapacity: view('positions', 'float32x2', 2),
            featureOffsets: view('offsets', 'uint32', 4)
          },
          sourceFeatureRows: view('rows', 'uint32', 3),
          validity: view('validity', 'uint32', 3),
          status: {
            complete: view('complete', 'uint32', 1),
            invalidCount: view('invalid', 'uint32', 1),
            layoutInvalid: view('layout', 'uint32', 1),
            vertexCount: view('count', 'uint32', 1)
          }
        };
        const bindings = {inputBuffer: batch.inputBuffer, decodedBatch: batch, output};
        expect(() => new GPUGeoParquetTable({...second, ...bindings})).toThrow(
          /same pageBatch template/
        );
        graph.add(new GPUGeoParquetTable({...first, ...bindings}));
        return {positions: outputs[0], complete: outputs[4]};
      }
    });
    try {
      for (const group of [first, second, first]) {
        const ticket = await stream.acquire(group.pageBatch);
        const encoder = device.createCommandEncoder();
        ticket.encode(encoder, {parameters: undefined});
        device.submit(encoder.finish());
        const read = Promise.all([
          readFloat32(ticket.output.positions, 2),
          readUint32(ticket.output.complete)
        ]);
        await ticket.releaseWhen(read);
        expect(await read).toEqual([group === first ? [1, 2] : [3, 4], [1]]);
      }
      expect(builds).toBe(1);
    } finally {
      stream.destroy();
    }
  } finally {
    for (const buffer of outputs) buffer.destroy();
  }
});
