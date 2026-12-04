// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {luma, type Buffer, type Device} from '@luma.gl/core';
import {webgpuAdapter} from '@luma.gl/core/webgpu';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {
  createGPUParquetEncodedPageBatchInputBuffer,
  planGPUParquetEncodedPageBatch
} from '@luma.gl/graph/gpu-parse';
import {afterAll, beforeAll, expect, it} from 'vitest';
import {importGraphBuffer} from '../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  frameGeoParquetFile,
  type GeoParquetFileRowGroup
} from '../../src/geospatial-analysis/geoparquet-table/geoparquet-file';
import {GPUGeoParquetTable} from '../../src/geospatial-analysis/geoparquet-table/gpu-geoparquet-table';
import type {
  GPUGeoParquetTableOutput,
  GPUGeoParquetTableProps
} from '../../src/geospatial-analysis/geoparquet-table/geoparquet-table-types';
import {nativeLineFixture} from '../geospatial/geoparquet-table/geoparquet-table-reference';
import {createOutputBuffer, readUint32, submitGraph} from '../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../utils/require-test-device';
import {FILE_CRS, FILE_EPOCH} from './geoparquet-file-reference';
import {
  makeNativePointBatch,
  makeNativePointSource,
  NATIVE_POINT_GEO,
  referenceNativePointGroup
} from './geoparquet-native-pagination-reference';

const UNWRITTEN_WORD = 0x5a5a5a5a;
let testDevice: Device | undefined;

beforeAll(async () => {
  testDevice = await luma.createDevice({
    id: 'geoparquet-native-pagination-device',
    type: 'webgpu',
    adapters: [webgpuAdapter],
    featureLevel: 'core-max',
    debug: true
  });
});
afterAll(() => testDevice?.destroy());

type GroupInput = Pick<
  GPUGeoParquetTableProps,
  'pageBatch' | 'rowCount' | 'geo' | 'geometryColumn' | 'nativeOffsetIndex'
> & {outputLengths: Pick<GeoParquetFileRowGroup['outputLengths'], 'positions' | 'lineOffsets'>};

async function readGroup(
  device: Device,
  group: GroupInput,
  kind: 'points' | 'lines',
  withPopulation = false
) {
  const graph = new GPUCommandGraph(device);
  const inputBuffer = createGPUParquetEncodedPageBatchInputBuffer(device, group.pageBatch);
  const buffers = new Map<string, Buffer>();
  const {rowCount, outputLengths} = group;
  try {
    const view = <Format extends 'float32x2' | 'uint32' | 'sint32'>(
      name: string,
      format: Format,
      length: number
    ) => {
      const wordCount = length * (format === 'float32x2' ? 2 : 1);
      const buffer = createOutputBuffer(device, wordCount);
      buffers.set(name, buffer);
      buffer.write(new Uint32Array(wordCount).fill(UNWRITTEN_WORD));
      return importGraphBuffer(graph, name, buffer, format, length);
    };
    const positions = view('positions', 'float32x2', outputLengths.positions);
    const featureOffsets = view('featureOffsets', 'uint32', rowCount + 1);
    const status = {
      complete: view('complete', 'uint32', 1),
      invalidCount: view('invalidCount', 'uint32', 1),
      layoutInvalid: view('layoutInvalid', 'uint32', 1),
      vertexCount: view('vertexCount', 'uint32', 1)
    };
    const rows = {
      validity: view('validity', 'uint32', rowCount),
      sourceFeatureRows: view('sourceFeatureRows', 'uint32', rowCount),
      attributes: withPopulation
        ? {
            population: {
              values: view('population', 'sint32', rowCount),
              validity: view('populationValidity', 'uint32', rowCount),
              complete: view('populationComplete', 'uint32', 1)
            }
          }
        : undefined
    };
    const output: GPUGeoParquetTableOutput =
      kind === 'points'
        ? {...rows, geometry: {kind, positionCapacity: positions, featureOffsets}, status}
        : {
            ...rows,
            geometry: {
              kind,
              positions,
              featureOffsets,
              lineOffsets: view('lineOffsets', 'uint32', outputLengths.lineOffsets)
            },
            status: {...status, lineCount: view('lineCount', 'uint32', 1)}
          };
    const table = new GPUGeoParquetTable({...group, inputBuffer, output});
    graph.add(table);
    const compiled = graph.compile();
    try {
      submitGraph(device, compiled);
      const words: Record<string, number[]> = {};
      for (const [name, buffer] of buffers) words[name] = await readUint32(buffer);
      return {words, metadata: table.metadata};
    } finally {
      compiled.destroy();
    }
  } finally {
    inputBuffer.destroy();
    for (const buffer of buffers.values()) buffer.destroy();
  }
}

it.each([
  false,
  true
])('matches aligned words and logical rows with required root=%s', async requiredRoot => {
  const device = testDevice;
  requireTestDevice(device);
  const fileToken = new Blob([new Uint8Array(12)]);
  const frame = (staggered: boolean) =>
    frameGeoParquetFile(fileToken, {
      openSource: () => makeNativePointSource(staggered, {requiredRoot}),
      scalarColumns: ['population']
    });
  const aligned = await frame(false);
  const staggered = await frame(true);
  expect(staggered.rowGroups.map(group => group.rowOffset)).toEqual([0, 6]);
  for (const rowGroup of staggered.rowGroups) {
    const groupIndex = rowGroup.rowGroupIndex;
    const expected = referenceNativePointGroup(groupIndex, {requiredRoot});
    const actual = await readGroup(device, rowGroup, 'points', true);
    expect(actual).toEqual(await readGroup(device, aligned.rowGroups[groupIndex], 'points', true));
    expect(actual.metadata).toMatchObject({crs: FILE_CRS, edges: 'spherical', epoch: FILE_EPOCH});
    expect(actual.words).toEqual({
      ...expected,
      positions: [...expected.positions, UNWRITTEN_WORD, UNWRITTEN_WORD]
    });
    expect(actual.words['sourceFeatureRows'].map(row => row + rowGroup.rowOffset)).toEqual(
      groupIndex === 0 ? [0, 1, 2, 3, 4, 5] : [6, 7, 8, 9, 10, 11]
    );
  }
});

it.each([
  ['shifted-null', 2, 0],
  ['page-count', 0, 1]
] as const)('rejects native leaf damage %s without publishing mispaired vertices', async (yDamage, invalidCount, layoutInvalid) => {
  const device = testDevice;
  requireTestDevice(device);
  const batch = makeNativePointBatch(0, true, {yDamage});
  const positionCapacity = yDamage === 'page-count' ? 5 : 4;
  const {words} = await readGroup(
    device,
    {
      pageBatch: planGPUParquetEncodedPageBatch(batch, {requireGPU: true}),
      geo: NATIVE_POINT_GEO,
      rowCount: batch.rowGroup.rowCount,
      outputLengths: {positions: positionCapacity, lineOffsets: 0}
    },
    'points',
    true
  );
  expect(words).toEqual({
    ...referenceNativePointGroup(0),
    positions: Array(2 * positionCapacity).fill(UNWRITTEN_WORD),
    featureOffsets: Array(7).fill(0),
    validity: Array(6).fill(0),
    complete: [0],
    invalidCount: [invalidCount],
    layoutInvalid: [layoutInvalid],
    vertexCount: [0]
  });
});

it.each(['x', 'y'] as const)('rejects a staggered Point with only %s set to NaN', async axis => {
  const device = testDevice;
  requireTestDevice(device);
  const options = {oneSidedNaN: axis};
  const expected = referenceNativePointGroup(0, options);
  expect(expected).toMatchObject({
    positions: [],
    featureOffsets: Array(7).fill(0),
    validity: Array(6).fill(0),
    complete: [0],
    invalidCount: [1],
    layoutInvalid: [0],
    vertexCount: [0]
  });
  const batch = makeNativePointBatch(0, true, options);
  const {words} = await readGroup(
    device,
    {
      pageBatch: planGPUParquetEncodedPageBatch(batch, {requireGPU: true}),
      geo: NATIVE_POINT_GEO,
      rowCount: batch.rowGroup.rowCount,
      outputLengths: {positions: 4, lineOffsets: 0}
    },
    'points',
    true
  );
  expect(words).toEqual({...expected, positions: Array(8).fill(UNWRITTEN_WORD)});
});

it.each([
  'unindexed-v1',
  'indexed-v1',
  'v2'
] as const)('checks a nested Y continuation with %s pages', async mode => {
  const device = testDevice;
  requireTestDevice(device);
  const aligned = nativeLineFixture('v2-boundary');
  const yFixture = nativeLineFixture(mode === 'v2' ? 'v2-continuation' : 'v1-continuation');
  const xColumn = aligned.batch.columns[0];
  const yColumn = yFixture.batch.columns[1];
  const rowGroup = {index: 0, rowOffset: 0, rowCount: 4};
  const batch = {...aligned.batch, rowGroup, columns: [xColumn, yColumn]};
  const frame = await frameGeoParquetFile(new Blob([new Uint8Array(12)]), {
    openSource: () => ({
      async getMetadata() {
        return {
          keyValueMetadata: {geo: aligned.geo},
          rowCount: 4,
          rowGroups: [
            {
              ...rowGroup,
              columns: [
                {path: xColumn.path, offsetIndexOffset: 128, offsetIndexByteLength: 20},
                {
                  path: yColumn.path,
                  ...(mode === 'indexed-v1' && {
                    offsetIndexOffset: 148,
                    offsetIndexByteLength: 20
                  })
                }
              ]
            }
          ],
          formatSpecificMetadata: {
            schema: [
              {name: 'schema', num_children: 1},
              {name: 'geometry', repetition_type: 1, num_children: 1, converted_type: 3},
              {name: 'list', repetition_type: 2, num_children: 1},
              {name: 'element', repetition_type: 0, num_children: 1, converted_type: 3},
              {name: 'list', repetition_type: 2, num_children: 1},
              {name: 'element', repetition_type: 0, num_children: 2},
              {name: 'x', repetition_type: 0, type: 5},
              {name: 'y', repetition_type: 0, type: 5}
            ]
          }
        };
      },
      async *readPages() {
        yield batch;
      },
      async close() {}
    })
  });
  expect(frame.rowGroups[0].nativeOffsetIndex).toEqual({x: true, y: mode === 'indexed-v1'});
  const {words} = await readGroup(device, frame.rowGroups[0], 'lines');
  const invalid = mode !== 'unindexed-v1';
  const expected = aligned.expected;
  expect(words).toEqual({
    positions: invalid
      ? Array(10).fill(UNWRITTEN_WORD)
      : Array.from(new Uint32Array(Float32Array.from(expected.positions).buffer)),
    featureOffsets: invalid ? Array(5).fill(0) : expected.featureOffsets,
    lineOffsets: invalid ? Array(9).fill(0) : [...expected.lineOffsets, ...Array(5).fill(5)],
    sourceFeatureRows: expected.sourceFeatureRows,
    validity: invalid ? Array(4).fill(0) : expected.validity,
    complete: [invalid ? 0 : 1],
    invalidCount: [0],
    layoutInvalid: [invalid ? 1 : 0],
    vertexCount: [invalid ? 0 : 5],
    lineCount: [invalid ? 0 : 3]
  });
});
