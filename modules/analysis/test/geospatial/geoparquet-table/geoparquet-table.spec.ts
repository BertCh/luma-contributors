// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {luma, type Buffer, type Device} from '@luma.gl/core';
import {webgpuAdapter} from '@luma.gl/core/webgpu';
import {GPUCommandGraph, type GraphDataView} from '@luma.gl/graph/gpu-core';
import {
  createGPUParquetEncodedPageBatchInputBuffer,
  planGPUParquetEncodedPageBatch,
  type LoadersGLParquetEncodedPageBatch
} from '@luma.gl/graph/gpu-parse';
import {afterAll, beforeAll, expect, it, onTestFinished} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  createGeoParquetPointGeometryView,
  GPUGeoParquetTable
} from '../../../src/geospatial-analysis/geoparquet-table/gpu-geoparquet-table';
import type {GPUGeoParquetTableOutput} from '../../../src/geospatial-analysis/geoparquet-table/geoparquet-table-types';
import {GPUPointInPolygonJoin} from '../../../src/gpu-spatial-analysis/spatial-join/gpu-point-in-polygon-join';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  fourWKBPointsFixture,
  geoMetadata,
  nativeLineFixture,
  nativeMalformedMultiPointFixture,
  nativePointFixture,
  nativePolygonFixture,
  nativeSingleLineFixture,
  normalizeExpectedGeoParquetRows,
  pointFixture,
  polygonFixture,
  singleWKBPointFixture,
  wkbEmptyMemberFixture,
  wkbLineFixture
} from './geoparquet-table-reference';

type Fixture = {
  batch: LoadersGLParquetEncodedPageBatch;
  geo: string;
  expected: ReturnType<typeof normalizeExpectedGeoParquetRows>;
};
type Kind = GPUGeoParquetTableOutput['geometry']['kind'];

type TestOptions = {
  attributeValues?: readonly (number | null)[];
  joinPoints?: boolean;
  corruptSourceCount?: boolean;
};

const UNWRITTEN = 0xa5a5a5a5;
let testDevice: Device | undefined;

beforeAll(async () => {
  // Vite can reload the graph and core modules when gpu-parse is first optimized. Own a
  // device from this module instance so its pipeline factory shares the resource classes.
  testDevice = await luma.createDevice({
    id: 'geoparquet-test-device',
    type: 'webgpu',
    adapters: [webgpuAdapter],
    featureLevel: 'core-max',
    debug: true
  });
});

afterAll(() => testDevice?.destroy());

async function compareGeometry(
  fixture: Fixture,
  kind: Kind,
  options: TestOptions = {}
): Promise<void> {
  const device = testDevice;
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const plan = planGPUParquetEncodedPageBatch(fixture.batch, {requireGPU: true});
  const input = createGPUParquetEncodedPageBatchInputBuffer(device, plan);
  const buffers = new Map<string, Buffer>();
  onTestFinished(() => {
    input.destroy();
    for (const buffer of buffers.values()) buffer.destroy();
  });
  const rowCount = fixture.expected.validity.length;
  const view = <Format extends 'float32x2' | 'uint32' | 'sint32'>(
    name: string,
    format: Format,
    length: number
  ): GraphDataView<Format> => {
    const wordsPerRow = format === 'float32x2' ? 2 : 1;
    const wordCount = (Math.max(1, length) + 1) * wordsPerRow;
    const buffer = createOutputBuffer(device, wordCount);
    buffer.write(new Uint32Array(wordCount).fill(UNWRITTEN));
    buffers.set(name, buffer);
    const backing = importGraphBuffer(graph, name, buffer, format);
    return graph.createDataView(backing.buffer, {format, length, byteOffset: 4 * wordsPerRow});
  };
  const read = async (name: string, length: number) =>
    (await readUint32(buffers.get(name)!, length + 1)).slice(1);
  const rowViews = {
    validity: view('validity', 'uint32', rowCount),
    sourceFeatureRows: view('sourceFeatureRows', 'uint32', rowCount),
    attributes: options.attributeValues
      ? {
          population: {
            values: view('population', 'sint32', rowCount),
            validity: view('populationValidity', 'uint32', rowCount),
            complete: view('populationComplete', 'uint32', 1)
          }
        }
      : undefined
  };
  const positionLength = options.joinPoints ? 5 : 128;
  const positions = view('positions', 'float32x2', positionLength);
  const featureOffsets = view('featureOffsets', 'uint32', rowCount + 1);
  const status = {
    complete: view('complete', 'uint32', 1),
    invalidCount: view('invalidCount', 'uint32', 1),
    layoutInvalid: view('layoutInvalid', 'uint32', 1),
    vertexCount: view('vertexCount', 'uint32', 1)
  };
  let output: GPUGeoParquetTableOutput;
  switch (kind) {
    case 'points':
      output = {
        ...rowViews,
        geometry: {positionCapacity: positions, featureOffsets, kind},
        status
      };
      break;
    case 'lines':
      output = {
        ...rowViews,
        geometry: {
          positions,
          featureOffsets,
          kind,
          lineOffsets: view('lineOffsets', 'uint32', 128)
        },
        status: {...status, lineCount: view('lineCount', 'uint32', 1)}
      };
      break;
    case 'polygons':
      output = {
        ...rowViews,
        geometry: {
          positions,
          featureOffsets,
          kind,
          polygonOffsets: view('polygonOffsets', 'uint32', 128),
          ringOffsets: view('ringOffsets', 'uint32', 128)
        },
        status: {
          ...status,
          polygonCount: view('polygonCount', 'uint32', 1),
          ringCount: view('ringCount', 'uint32', 1)
        }
      };
      break;
  }
  const props = {pageBatch: plan, inputBuffer: input, geo: fixture.geo, rowCount, output};
  if (options.corruptSourceCount) {
    Object.assign(fixture.batch.columns[0], {valueCount: rowCount});
    expect(() => graph.add(new GPUGeoParquetTable(props))).toThrow(
      /^GPUGeoParquetTable pageBatch planned slot count for geometry/
    );
    expect(await read('validity', rowCount)).toEqual([UNWRITTEN, UNWRITTEN]);
    return;
  }
  const table = new GPUGeoParquetTable(props);
  graph.add(table);
  const compiled = graph.compile();
  onTestFinished(() => compiled.destroy());
  submitGraph(device, compiled);
  const expected = fixture.expected;
  const [vertexCount] = await read('vertexCount', 1);
  expect(await read('complete', 1)).toEqual([expected.complete]);
  expect(await read('layoutInvalid', 1)).toEqual([expected.layoutInvalid]);
  expect(await read('invalidCount', 1)).toEqual([expected.invalidCount]);
  expect(vertexCount).toBe(expected.vertexCount);
  const featureValues = await read('featureOffsets', rowCount + 1);
  expect(featureValues).toEqual(expected.featureOffsets);
  expect(await read('sourceFeatureRows', rowCount)).toEqual(expected.sourceFeatureRows);
  expect(await read('validity', rowCount)).toEqual(expected.validity);
  const actual = (
    await readFloat32(buffers.get('positions')!, expected.positions.length + 2)
  ).slice(2);
  expect(actual.every(Number.isFinite)).toBe(true);
  expect(actual).toEqual(expected.positions);
  if (kind === 'points') expect(featureValues.at(-1)).toBe(vertexCount);
  if (kind === 'lines') {
    const [lineCount] = await read('lineCount', 1);
    const lineOffsets = await read('lineOffsets', expected.lineOffsets.length + 1);
    expect(lineCount).toBe(expected.lineCount);
    expect(lineOffsets).toEqual([...expected.lineOffsets, expected.vertexCount]);
    expect(featureValues.at(-1)).toBe(lineCount);
    expect(lineOffsets[lineCount]).toBe(vertexCount);
  }
  if (kind === 'polygons') {
    const [polygonCount] = await read('polygonCount', 1);
    const [ringCount] = await read('ringCount', 1);
    const polygonOffsets = await read('polygonOffsets', expected.polygonOffsets.length + 1);
    const ringOffsets = await read('ringOffsets', expected.ringOffsets.length + 1);
    expect(polygonCount).toBe(expected.polygonCount);
    expect(ringCount).toBe(expected.ringCount);
    expect(polygonOffsets).toEqual([...expected.polygonOffsets, expected.ringCount]);
    expect(ringOffsets).toEqual([...expected.ringOffsets, expected.vertexCount]);
    expect(featureValues.at(-1)).toBe(polygonCount);
    expect(polygonOffsets[polygonCount]).toBe(ringCount);
    expect(ringOffsets[ringCount]).toBe(vertexCount);
  }
  if (options.attributeValues) {
    expect(await read('populationComplete', 1)).toEqual([1]);
    expect((await read('population', rowCount)).map(value => value | 0)).toEqual(
      options.attributeValues.map(value => value ?? 0)
    );
    expect(await read('populationValidity', rowCount)).toEqual(
      options.attributeValues.map(value => (value === null ? 0 : 1))
    );
  }
  if (options.joinPoints) {
    await comparePointJoin(device, buffers, positionLength, rowCount, vertexCount);
  }
}

async function comparePointJoin(
  device: Device,
  tableBuffers: ReadonlyMap<string, Buffer>,
  positionCapacity: number,
  rowCount: number,
  vertexCount: number
): Promise<void> {
  const graph = new GPUCommandGraph(device);
  const owned: Buffer[] = [];
  onTestFinished(() => {
    for (const buffer of owned) buffer.destroy();
  });
  const makeInput = <Format extends 'float32x2' | 'uint32'>(
    name: string,
    format: Format,
    values: Float32Array | Uint32Array
  ) => {
    const buffer = createInputBuffer(device, values);
    owned.push(buffer);
    return importGraphBuffer(graph, name, buffer, format);
  };
  const makeOutput = (name: string, length: number) => {
    const buffer = createOutputBuffer(device, length);
    owned.push(buffer);
    return {buffer, view: importGraphBuffer(graph, name, buffer, 'uint32')};
  };
  const positions = importGraphBuffer(
    graph,
    'input-points',
    tableBuffers.get('positions')!,
    'float32x2'
  );
  const offsets = importGraphBuffer(
    graph,
    'input-offsets',
    tableBuffers.get('featureOffsets')!,
    'uint32'
  );
  const exact = createGeoParquetPointGeometryView(
    graph,
    {
      kind: 'points',
      positionCapacity: graph.createDataView(positions.buffer, {
        format: 'float32x2',
        length: positionCapacity,
        byteOffset: 8
      }),
      featureOffsets: graph.createDataView(offsets.buffer, {
        format: 'uint32',
        length: rowCount + 1,
        byteOffset: 4
      })
    },
    vertexCount
  );
  expect(exact.positions.length).toBe(4);
  const rows = makeOutput('joined-rows', rowCount);
  const memberships = makeOutput('membership-count', 1);
  const overflow = makeOutput('join-overflow', 1);
  graph.add(
    new GPUPointInPolygonJoin({
      points: exact,
      polygons: {
        kind: 'polygons',
        positions: makeInput('polygon', 'float32x2', Float32Array.of(-1, -1, 2, -1, 2, 2, -1, 2)),
        featureOffsets: makeInput('polygon-feature-offsets', 'uint32', Uint32Array.of(0, 1)),
        polygonOffsets: makeInput('polygon-offsets', 'uint32', Uint32Array.of(0, 1)),
        ringOffsets: makeInput('polygon-ring-offsets', 'uint32', Uint32Array.of(0, 4))
      },
      candidateCapacity: 8,
      output: {
        pointFeatureRows: rows.view,
        polygonMembershipCounts: memberships.view,
        status: {overflow: overflow.view}
      }
    })
  );
  const compiled = graph.compile();
  onTestFinished(() => compiled.destroy());
  submitGraph(device, compiled);
  expect(await readUint32(rows.buffer, 4)).toEqual([0, 0xffffffff, 0, 0xffffffff]);
  expect(await readUint32(memberships.buffer, 1)).toEqual([2]);
  expect(await readUint32(overflow.buffer, 1)).toEqual([0]);
}

it('decodes nullable WKB pages and aligns a nullable INT32 attribute with different page boundaries', async () => {
  await compareGeometry(pointFixture(), 'points', {attributeValues: [2, null, -11, 0, 29]});
});

it('adapts four WKB points from the minimum five slots to an exact point-in-polygon input', async () => {
  await compareGeometry(fourWKBPointsFixture(), 'points', {joinPoints: true});
});

it('refuses a changed source count before publishing any validity words', async () => {
  const fixture = singleWKBPointFixture();
  await compareGeometry(
    {
      ...fixture,
      expected: normalizeExpectedGeoParquetRows([null, null])
    },
    'points',
    {corruptSourceCount: true}
  );
});

it('retains top-level empty WKB points and refuses an empty MultiPoint member', async () => {
  await compareGeometry(wkbEmptyMemberFixture(), 'points');
});

it('decodes WKB multipolygons with a hole, mixed-endian children and an empty polygon', async () => {
  await compareGeometry(polygonFixture(), 'polygons');
});

it('decodes required WKB lines with a distinct empty part', async () => {
  await compareGeometry(wkbLineFixture(), 'lines');
});

it('counts one part for a native required LineString with three vertices', async () => {
  await compareGeometry(nativeSingleLineFixture(), 'lines');
});

it('counts two unusable coordinates in one native LineString as one rejected feature', async () => {
  await compareGeometry(nativeSingleLineFixture(true), 'lines');
});

it('continues a native line across properly framed V1 pages', async () => {
  await compareGeometry(nativeLineFixture('v1-continuation'), 'lines');
});

it('accepts native V2 pages that start at a feature boundary', async () => {
  await compareGeometry(nativeLineFixture('v2-boundary'), 'lines');
});

it('marks V2 continuation as a row-group layout failure', async () => {
  const fixture = nativeLineFixture('v2-continuation');
  await compareGeometry(
    {
      ...fixture,
      expected: {
        ...normalizeExpectedGeoParquetRows([null, null, null, null]),
        complete: 0,
        layoutInvalid: 1
      }
    },
    'lines'
  );
});

it('reports a native root count mismatch separately from rejected rows', async () => {
  const fixture = nativeLineFixture('v2-boundary');
  await compareGeometry(
    {
      ...fixture,
      expected: {
        ...normalizeExpectedGeoParquetRows([null, null, null]),
        complete: 0,
        layoutInvalid: 1
      }
    },
    'lines'
  );
});

it('withholds native offset and validity results when both leaf streams disagree', async () => {
  const fixture = nativeLineFixture('v1-mismatch');
  await compareGeometry(
    {
      ...fixture,
      expected: {...normalizeExpectedGeoParquetRows([false, null, null, null]), complete: 0}
    },
    'lines'
  );
});

it('refuses a native MultiPoint continuation after a null root even when the leaves agree', async () => {
  await compareGeometry(nativeMalformedMultiPointFixture('null-parent'), 'points');
});

it('refuses a native MultiPoint with an empty member', async () => {
  await compareGeometry(nativeMalformedMultiPointFixture('empty-member'), 'points');
});

it('removes empty native points while retaining their source rows and validity', async () => {
  await compareGeometry(nativePointFixture(), 'points');
});

it('inserts the feature-to-polygon level for native single polygons', async () => {
  await compareGeometry(nativePolygonFixture(), 'polygons');
});

it('rewrites sentinel terminal and status words for an empty row group', async () => {
  const fixture = pointFixture();
  const column = fixture.batch.columns[0];
  await compareGeometry(
    {
      batch: {...fixture.batch, columns: [{...column, valueCount: 0, pages: []}]},
      geo: geoMetadata('WKB', []),
      expected: normalizeExpectedGeoParquetRows([])
    },
    'points'
  );
});
