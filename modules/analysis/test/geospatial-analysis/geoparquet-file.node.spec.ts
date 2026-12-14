// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {readParquet} from 'parquet-wasm/node';
import {expect, it, vi} from 'vitest';
import {planGPUParquetEncodedPageBatch} from '@luma.gl/graph/gpu-parse';
import {
  frameGeoParquetFile,
  scanGeoParquetRowGroups,
  routeGeoParquetFileUpload,
  type GeoParquetPageSource
} from '../../src/geospatial-analysis/geoparquet-table/index';
import {
  countGeoParquetBackingBytes,
  preflightGeoParquetPlanning
} from '../../src/geospatial-analysis/geoparquet-table/geoparquet-file-budget';
import type {GeoParquetFooterElement} from '../../src/geospatial-analysis/geoparquet-table/geoparquet-file-schema';
import {
  decodeGeoParquetReference,
  FILE_CRS,
  FILE_EPOCH,
  FILE_GEO,
  makeLegacyGeoParquetFrame,
  makeGeoParquetTestFile,
  openGeoParquetTestSource,
  packGeoParquetGroupReference
} from './geoparquet-file-reference';

const fileOptions = {
  openSource: openGeoParquetTestSource,
  scalarColumns: ['population', 'measurement']
};

function withFooterSchema(geo: string, schema: readonly GeoParquetFooterElement[]) {
  return (file: Blob): GeoParquetPageSource => {
    const source = openGeoParquetTestSource(file);
    return {
      async getMetadata(options) {
        return {
          ...(await source.getMetadata(options)),
          keyValueMetadata: {geo},
          formatSpecificMetadata: {schema}
        };
      },
      readPages() {
        throw new Error('Rejected schema opened the page iterator');
      },
      close: () => source.close()
    };
  };
}

it.each([
  false,
  true
])('frames a sliced complete file with Parquet data page V2=%s', async useDataPageV2 => {
  const file = await makeGeoParquetTestFile({useDataPageV2});
  const pooled = new Uint8Array(file.length + 15).fill(0xe7);
  pooled.set(file, 9);
  const frame = await frameGeoParquetFile(pooled.subarray(9, 9 + file.length), fileOptions);
  const decoded = decodeGeoParquetReference(file, readParquet);
  expect(frame.rowCount).toBe(decoded.rows.length);
  expect(frame.geometryKind).toBe('points');
  expect(frame.metadata).toMatchObject({columnName: 'shape', crs: FILE_CRS, epoch: FILE_EPOCH});
  expect(frame.metadata.crs).toEqual(decoded.metadata.crs);
  expect(frame.metadata.epoch).toBe(decoded.metadata.epoch);
  expect(
    frame.rowGroups.map(group => [group.rowGroupIndex, group.rowOffset, group.rowCount])
  ).toEqual([
    [0, 0, 3],
    [1, 3, 3]
  ]);
  for (const group of frame.rowGroups) {
    const batch = group.pageBatch.source;
    expect(batch.columns.map(column => column.path.join('.')).sort()).toEqual([
      'measurement',
      'population',
      'shape'
    ]);
    expect(batch.columns.flatMap(column => column.pages.map(page => page.type))).toEqual(
      Array(3).fill(useDataPageV2 ? 'data-v2' : 'data-v1')
    );
    const retained = new Set<ArrayBufferLike>();
    countGeoParquetBackingBytes(batch, retained);
    // At least two WKB values × three uint32 offset/length arrays are retained in
    // addition to uploadData. The three definition streams also have run descriptors.
    expect(countGeoParquetBackingBytes(group.pageBatch, retained)).toBeGreaterThanOrEqual(
      group.pageBatch.uploadData.byteLength + 24 + 3 * 16
    );
    expect(group.attributes).toEqual({population: 'sint32', measurement: 'float32'});
    expect(group.outputLengths).toMatchObject({positions: 2, featureOffsets: 4});
  }

  expect(packGeoParquetGroupReference(decoded.rows, 0, 3)).toEqual({
    positions: [14.25, -7.5, Math.fround(1 / 3), 26.125],
    featureOffsets: [0, 1, 1, 2],
    validity: [1, 0, 1],
    sourceFeatureRows: [0, 1, 2],
    population: [-17, 0, 0],
    populationValidity: [1, 1, 0],
    measurement: [0, -0.5, 0],
    measurementValidity: [0, 1, 1]
  });
  expect(packGeoParquetGroupReference(decoded.rows, 3, 3)).toEqual({
    positions: [-4.5, 13.75],
    featureOffsets: [0, 0, 1, 1],
    validity: [1, 1, 0],
    sourceFeatureRows: [0, 1, 2],
    population: [4001, 0, -9],
    populationValidity: [1, 0, 1],
    measurement: [7.25, 0, -13.5],
    measurementValidity: [1, 0, 1]
  });
});

it('validates byte length and the projected column names before planning', async () => {
  await expect(frameGeoParquetFile(new Uint8Array(11), fileOptions)).rejects.toThrow(
    /^GPUGeoParquetTable file\.byteLength must be an integer in \[12, 268435456\]/
  );
  const file = await makeGeoParquetTestFile();
  await expect(
    frameGeoParquetFile(file, {...fileOptions, scalarColumns: ['population', 'population']})
  ).rejects.toThrow(
    /^GPUGeoParquetTable scalarColumns must contain distinct nonempty top-level column names/
  );
  await expect(
    frameGeoParquetFile(file, {...fileOptions, scalarColumns: ['shape']})
  ).rejects.toThrow(/^GPUGeoParquetTable scalarColumns must exclude the selected geometryColumn/);
  await expect(
    frameGeoParquetFile(file, {...fileOptions, geometryColumn: 'absent'})
  ).rejects.toThrow(/^GPUGeoParquetTable geometryColumn must name an entry in geo\.columns/);
  await expect(
    frameGeoParquetFile(file, {...fileOptions, scalarColumns: ['absent']})
  ).rejects.toThrow(
    /^GPUGeoParquetTable scalarColumns\.absent must name a top-level field in the Parquet footer schema/
  );
});

it.each([
  {converted_type: 5, logicalType: {DECIMAL: {precision: 6, scale: 2}}},
  {converted_type: 13},
  {logicalType: {INTEGER: {bitWidth: 32, isSigned: false}}}
] satisfies Partial<GeoParquetFooterElement>[])('rejects annotated INT32 scalar %j before reading pages', async annotation => {
  const file = await makeGeoParquetTestFile();
  const schema: GeoParquetFooterElement[] = [
    {name: 'schema', num_children: 2},
    {name: 'shape', type: 6, repetition_type: 1},
    {name: 'population', type: 1, repetition_type: 1, ...annotation}
  ];
  await expect(
    frameGeoParquetFile(file, {
      openSource: withFooterSchema(FILE_GEO, schema),
      scalarColumns: ['population']
    })
  ).rejects.toThrow(
    /^GPUGeoParquetTable scalarColumns\.population must be signed INT32 or unannotated FLOAT/
  );
});

it('refuses a required native LineString with an optional coordinate struct before reading pages', async () => {
  const file = await makeGeoParquetTestFile();
  const geo = JSON.stringify({
    version: '1.1.0',
    primary_column: 'shape',
    columns: {
      shape: {encoding: 'linestring', geometry_types: ['LineString']}
    }
  });
  const openSource = withFooterSchema(geo, [
    {name: 'schema', num_children: 1},
    {name: 'shape', repetition_type: 0, num_children: 1, converted_type: 3},
    {name: 'list', repetition_type: 2, num_children: 1},
    {name: 'element', repetition_type: 1, num_children: 2},
    {name: 'x', repetition_type: 0, type: 5},
    {name: 'y', repetition_type: 0, type: 5}
  ]);
  await expect(frameGeoParquetFile(file, {openSource})).rejects.toThrow(
    /^GPUGeoParquetTable geometryColumn native schema must have a required or optional root and no optional children/
  );
});

it('decodes an unsigned physical INT32 through WASM without changing its value to minus one', async () => {
  const file = await makeGeoParquetTestFile({unsignedPopulation: true});
  const uploadFramed = vi.fn(async () => 0);
  const value = await routeGeoParquetFileUpload(file, {
    ...fileOptions,
    uploadFramed,
    async uploadFallback(original, reason) {
      expect(original).toBe(file);
      expect((reason as Error).message).toMatch(
        /^GPUGeoParquetTable scalarColumns\.population must be signed INT32/
      );
      return decodeGeoParquetReference(file, readParquet).rows[0].population;
    }
  });
  expect(uploadFramed).not.toHaveBeenCalled();
  expect(value).toBe(4294967295);
});

it('counts descriptor storage in addition to upload copies and counts buffers only once', () => {
  const batch = makeLegacyGeoParquetFrame(0);
  const plan = planGPUParquetEncodedPageBatch(batch, {requireGPU: true});
  const retained = new Set<ArrayBufferLike>();
  expect(countGeoParquetBackingBytes(batch, retained)).toBe(72);
  expect(countGeoParquetBackingBytes(plan, retained)).toBe(plan.uploadData.byteLength + 24 + 48);
  expect(countGeoParquetBackingBytes({alias: plan.uploadData.subarray(1)}, retained)).toBe(0);
});

it('bounds column slots, page slots, dictionary cardinality and upload before allocating a plan', () => {
  const batch = makeLegacyGeoParquetFrame(0);
  const column = batch.columns[0];
  const page = column.pages[0];
  const check = (replacement: typeof column, maximumUploadBytes = 4096) =>
    preflightGeoParquetPlanning(
      'GPUGeoParquetTable',
      {...batch, columns: [replacement]},
      100,
      maximumUploadBytes,
      4096
    );
  expect(() => check({...column, valueCount: 101})).toThrow(
    /^GPUGeoParquetTable pageBatch column valueCount/
  );
  expect(() => check({...column, pages: [{...page, valueCount: 101}]})).toThrow(
    /^GPUGeoParquetTable pageBatch page valueCount/
  );
  expect(() =>
    check({...column, dictionary: {...page, type: 'dictionary', valueCount: 101}})
  ).toThrow(/^GPUGeoParquetTable pageBatch dictionary valueCount/);
  expect(() => check(column, 60)).toThrow(
    /^GPUGeoParquetTable pageBatch planned upload byteLength/
  );
  expect(() => preflightGeoParquetPlanning('GPUGeoParquetTable', batch, 100, 4096, 1)).toThrow(
    /^GPUGeoParquetTable file additional planned frame byteLength/
  );
});

it('refuses mixed geometry and accepts untyped WKB when the caller supplies its geometry kind', async () => {
  const mixed = await makeGeoParquetTestFile({
    geo: FILE_GEO.replace('["Point"]', '["Point","LineString"]')
  });
  await expect(frameGeoParquetFile(mixed, fileOptions)).rejects.toThrow(
    /^GPUGeoParquetTable geo\.columns geometry_types must declare only XY types/
  );
  const untyped = await makeGeoParquetTestFile({geo: FILE_GEO.replace('["Point"]', '[]')});
  await expect(frameGeoParquetFile(untyped, fileOptions)).rejects.toThrow(
    /^GPUGeoParquetTable geometryKind must be points, lines or polygons/
  );
  await expect(
    frameGeoParquetFile(untyped, {...fileOptions, geometryKind: 'points'})
  ).resolves.toMatchObject({geometryKind: 'points', rowCount: 6});
});

it('sends the original complete file to the CPU route for unsupported geometry pages', async () => {
  const file = await makeGeoParquetTestFile({geometryEncoding: 'DELTA_BYTE_ARRAY'});
  const uploadFramed = vi.fn(async () => undefined);
  const uploadFallback = vi.fn(async (original: Blob | Uint8Array, reason: unknown) => {
    expect(original).toBe(file);
    expect(reason).toBeInstanceOf(Error);
    expect((reason as Error).message).toMatch(
      /^GPUGeoParquetTable pageBatch page encoding DELTA_BYTE_ARRAY requires CPU fallback/
    );
    return decodeGeoParquetReference(file, readParquet);
  });
  const decoded = await routeGeoParquetFileUpload(file, {
    ...fileOptions,
    uploadFramed,
    uploadFallback
  });
  expect(uploadFramed).not.toHaveBeenCalled();
  expect(uploadFallback).toHaveBeenCalledTimes(1);
  expect(decoded?.rows[4]).toEqual({geometry: [-4.5, 13.75], population: null, measurement: null});
});

it('closes an incomplete source and withholds the entire upload after a missing row group', async () => {
  const file = await makeGeoParquetTestFile();
  const uploadFramed = vi.fn();
  const close = vi.fn<GeoParquetPageSource['close']>();
  const openSource = (blob: Blob): GeoParquetPageSource => {
    const source = openGeoParquetTestSource(blob);
    close.mockImplementation(() => source.close());
    return {
      getMetadata: options => source.getMetadata(options),
      async *readPages(options) {
        for await (const group of source.readPages(options)) {
          yield group;
          return;
        }
      },
      close
    };
  };
  const uploadFallback = vi.fn(async (_file: Blob | Uint8Array, reason: unknown) => {
    expect(close).toHaveBeenCalledTimes(1);
    expect((reason as Error).message).toMatch(
      /^GPUGeoParquetTable file\.rowGroups must cover the complete footer row count/
    );
    return 'fallback';
  });
  await expect(
    routeGeoParquetFileUpload(file, {...fileOptions, openSource, uploadFramed, uploadFallback})
  ).resolves.toBe('fallback');
  expect(uploadFramed).not.toHaveBeenCalled();
  expect(uploadFallback).toHaveBeenCalledTimes(1);
});

it('keeps GPU errors and cancellation out of the CPU fallback route', async () => {
  const file = await makeGeoParquetTestFile();
  const uploadFallback = vi.fn();
  const failure = new Error('GPU upload failed');
  const uploadFramed = vi.fn(async () => {
    throw failure;
  });
  await expect(
    routeGeoParquetFileUpload(file, {...fileOptions, uploadFramed, uploadFallback})
  ).rejects.toBe(failure);
  expect(uploadFramed).toHaveBeenCalledTimes(1);

  const controller = new AbortController();
  const openSource = vi.fn(openGeoParquetTestSource);
  controller.abort();
  await expect(
    routeGeoParquetFileUpload(file, {
      ...fileOptions,
      openSource,
      signal: controller.signal,
      uploadFramed,
      uploadFallback
    })
  ).rejects.toMatchObject({name: 'AbortError'});
  expect(openSource).not.toHaveBeenCalled();
  expect(uploadFallback).not.toHaveBeenCalled();
});

async function collectGroups(stream: ReturnType<typeof scanGeoParquetRowGroups>) {
  const groups = [];
  for await (const group of stream) groups.push(group);
  return groups;
}

it('reads only selected encoded groups and columns with absolute file offsets', async () => {
  const source = openGeoParquetTestSource(new Blob([await makeGeoParquetTestFile()]));
  const read = vi.spyOn(source, 'readPages');
  const close = vi.spyOn(source, 'close');
  try {
    const groups = await collectGroups(
      scanGeoParquetRowGroups(source, {
        rowGroups: [1],
        scalarColumns: ['measurement']
      })
    );
    expect(read).toHaveBeenCalledWith(
      expect.objectContaining({
        rowGroups: [1],
        columns: ['shape', 'measurement']
      })
    );
    expect(groups).toHaveLength(1);
    expect(groups[0]).toMatchObject({
      rowOffset: 3,
      rowGroupIndex: 1,
      rowCount: 3,
      attributes: {measurement: 'float32'}
    });
    expect(groups[0].pageBatch.cpuFallbackPageCount).toBe(0);
    expect(groups[0].pageBatch.source.columns.map(column => column.path[0]).sort()).toEqual([
      'measurement',
      'shape'
    ]);
    expect(await collectGroups(scanGeoParquetRowGroups(source, {rowGroups: []}))).toEqual([]);
    await expect(
      collectGroups(scanGeoParquetRowGroups(source, {rowGroups: [1, 0]}))
    ).rejects.toThrow(/strictly increasing/);
    expect(read).toHaveBeenCalledTimes(1);
    await expect(
      collectGroups(scanGeoParquetRowGroups(source, {maximumGroupBytes: 1}))
    ).rejects.toThrow(/byteLength/);
    const controller = new AbortController();
    const stream = scanGeoParquetRowGroups(source, {signal: controller.signal});
    expect((await stream.next()).value).toMatchObject({rowGroupIndex: 0});
    controller.abort();
    await expect(stream.next()).rejects.toMatchObject({name: 'AbortError'});
    expect(close).not.toHaveBeenCalled();
  } finally {
    await source.close();
  }
});

it('rejects extra, omitted and residual groups instead of reporting inexact rows', async () => {
  const source = openGeoParquetTestSource(new Blob([await makeGeoParquetTestFile()]));
  const borrowed = {getMetadata: source.getMetadata.bind(source), close: source.close.bind(source)};
  try {
    for (const failure of ['extra', 'missing', 'residual']) {
      const invalid: GeoParquetPageSource = {
        ...borrowed,
        async *readPages(options) {
          if (failure === 'missing') return;
          for await (const batch of source.readPages({
            ...options,
            rowGroups: failure === 'extra' ? [0, 1] : [1]
          })) {
            yield failure === 'residual' ? {...batch, residualFilter: {}} : batch;
          }
        }
      };
      await expect(
        collectGroups(scanGeoParquetRowGroups(invalid, {rowGroups: [1]}))
      ).rejects.toThrow(/requested|unfiltered/);
    }
  } finally {
    await source.close();
  }
});
