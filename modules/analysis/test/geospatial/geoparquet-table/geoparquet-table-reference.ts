// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  LoadersGLParquetEncodedColumnChunk,
  LoadersGLParquetEncodedPage,
  LoadersGLParquetEncodedPageBatch
} from '@luma.gl/graph/gpu-parse';

type Coordinate = readonly [number, number];
type Line = readonly Coordinate[];
type Polygon = readonly Line[];

type ExpectedRow =
  | {points: readonly Coordinate[]}
  | {lines: readonly Line[]}
  | {polygons: readonly Polygon[]}
  | null
  | false;

/** Independent oracle over known decoded geometry, without reading its serialized representation. */
export function normalizeExpectedGeoParquetRows(rows: readonly ExpectedRow[]) {
  const positions: number[] = [];
  const featureOffsets = [0];
  const lineOffsets = [0];
  const polygonOffsets = [0];
  const ringOffsets = [0];
  const validity: number[] = [];
  let featureCursor = 0;
  let invalidCount = 0;
  const append = (line: Line) => {
    for (const [x, y] of line) positions.push(Math.fround(x), Math.fround(y));
  };
  for (const row of rows) {
    validity.push(row ? 1 : 0);
    if (row === false) invalidCount++;
    if (row && 'points' in row) {
      append(row.points);
      featureCursor += row.points.length;
    }
    if (row && 'lines' in row) {
      for (const line of row.lines) {
        append(line);
        lineOffsets.push(positions.length / 2);
      }
      featureCursor += row.lines.length;
    }
    if (row && 'polygons' in row) {
      for (const polygon of row.polygons) {
        for (const ring of polygon) {
          append(ring);
          ringOffsets.push(positions.length / 2);
        }
        polygonOffsets.push(ringOffsets.length - 1);
      }
      featureCursor += row.polygons.length;
    }
    featureOffsets.push(featureCursor);
  }
  return {
    positions,
    featureOffsets,
    lineOffsets,
    polygonOffsets,
    ringOffsets,
    validity,
    sourceFeatureRows: rows.map((_, index) => index),
    vertexCount: positions.length / 2,
    lineCount: lineOffsets.length - 1,
    polygonCount: polygonOffsets.length - 1,
    ringCount: ringOffsets.length - 1,
    invalidCount,
    layoutInvalid: 0,
    complete: invalidCount === 0 ? 1 : 0
  };
}

function block(parts: readonly Uint8Array[]): Uint8Array {
  const bytes = new Uint8Array(parts.reduce((length, part) => length + part.length, 0));
  let byteIndex = 0;
  for (const part of parts) {
    bytes.set(part, byteIndex);
    byteIndex += part.length;
  }
  return bytes;
}

function word(value: number, littleEndian: boolean): Uint8Array {
  const bytes = new Uint8Array(4);
  new DataView(bytes.buffer).setUint32(0, value, littleEndian);
  return bytes;
}

function scalars(values: readonly number[], littleEndian: boolean): Uint8Array {
  const bytes = new Uint8Array(8 * values.length);
  const view = new DataView(bytes.buffer);
  values.forEach((value, index) => view.setFloat64(8 * index, value, littleEndian));
  return bytes;
}

function geometry(type: number, littleEndian: boolean, body: Uint8Array): Uint8Array {
  return block([Uint8Array.of(littleEndian ? 1 : 0), word(type, littleEndian), body]);
}

function point(coordinate: Coordinate, littleEndian: boolean): Uint8Array {
  return geometry(1, littleEndian, scalars(coordinate, littleEndian));
}

function polygon(rings: Polygon, littleEndian: boolean): Uint8Array {
  const bytes = rings.map(ring =>
    block([word(ring.length, littleEndian), scalars(ring.flat(), littleEndian)])
  );
  return geometry(3, littleEndian, block([word(rings.length, littleEndian), ...bytes]));
}

/** Hybrid RLE, one one-value run per level, with one payload byte (levels in [0, 7]). */
function packLevels(levels: readonly number[]): Uint8Array {
  return Uint8Array.from(levels.flatMap(level => [2, level]));
}

function dataPage(
  pageOrdinal: number,
  valueCount: number,
  nonNullValueCount: number,
  values: Uint8Array,
  definitions?: readonly number[],
  repetitions?: readonly number[],
  type: 'data-v1' | 'data-v2' = 'data-v2'
): LoadersGLParquetEncodedPage {
  const repetitionBytes = repetitions ? packLevels(repetitions) : new Uint8Array(0);
  const definitionBytes = definitions ? packLevels(definitions) : new Uint8Array(0);
  const repetitionHeader =
    repetitions && type === 'data-v1' ? word(repetitionBytes.length, true) : new Uint8Array(0);
  const definitionHeader =
    definitions && type === 'data-v1' ? word(definitionBytes.length, true) : new Uint8Array(0);
  const definitionOffset =
    repetitionHeader.length + repetitionBytes.length + definitionHeader.length;
  const data = block([
    repetitionHeader,
    repetitionBytes,
    definitionHeader,
    definitionBytes,
    values
  ]);
  return {
    type,
    pageOrdinal,
    valueCount,
    nonNullValueCount,
    data,
    encoding: 'PLAIN',
    compression: 'UNCOMPRESSED',
    compressionState: 'decompressed',
    compressedByteLength: data.length,
    uncompressedByteLength: data.length,
    repetitionLevelEncoding: repetitions ? 'RLE' : undefined,
    definitionLevelEncoding: definitions ? 'RLE' : undefined,
    repetitionLevels: repetitions
      ? {byteOffset: repetitionHeader.length, byteLength: repetitionBytes.length}
      : undefined,
    definitionLevels: definitions
      ? {byteOffset: definitionOffset, byteLength: definitionBytes.length}
      : undefined,
    values: {byteOffset: definitionOffset + definitionBytes.length, byteLength: values.length}
  };
}

function column(
  path: string[],
  physicalType: string,
  maxDefinitionLevel: number,
  maxRepetitionLevel: number,
  pages: readonly LoadersGLParquetEncodedPage[]
): LoadersGLParquetEncodedColumnChunk {
  return {
    path,
    physicalType,
    maxDefinitionLevel,
    maxRepetitionLevel,
    compression: 'UNCOMPRESSED',
    valueCount: pages.reduce((sum, page) => sum + page.valueCount, 0),
    pages
  };
}

export function pageBatch(
  columns: readonly LoadersGLParquetEncodedColumnChunk[]
): LoadersGLParquetEncodedPageBatch {
  return {
    shape: 'parquet-encoded-pages',
    rowGroup: {},
    projectedColumns: Array.from(new Set(columns.map(entry => entry.path[0]))),
    filterColumns: [],
    columns
  };
}

export function geoMetadata(
  encoding: string,
  geometryTypes: readonly string[],
  crs?: unknown
): string {
  return JSON.stringify({
    version: '1.1.0',
    primary_column: 'geometry',
    columns: {geometry: {encoding, geometry_types: geometryTypes, crs}}
  });
}

function wkbColumn(
  pages: readonly (readonly (Uint8Array | null)[])[],
  optional = true
): LoadersGLParquetEncodedColumnChunk {
  return column(
    ['geometry'],
    'BYTE_ARRAY',
    optional ? 1 : 0,
    0,
    pages.map((rows, pageOrdinal) => {
      const values = rows.filter((value): value is Uint8Array => value !== null);
      return dataPage(
        pageOrdinal,
        rows.length,
        values.length,
        block(values.flatMap(value => [word(value.length, true), value])),
        optional ? rows.map(value => (value ? 1 : 0)) : undefined
      );
    })
  );
}

export function pointFixture() {
  const midpointAbove = 1 + 2 ** -24 + 2 ** -52;
  const first = [midpointAbove, -7.25] as const;
  const second = [-100.125, 42.5] as const;
  const third = [18.75, -0.125] as const;
  const multi = geometry(
    4,
    false,
    block([word(2, false), point(second, true), point(third, false)])
  );
  const empty = point([Number.NaN, Number.NaN], false);
  const truncated = point([4, 9], true).subarray(0, 20);
  const sources = wkbColumn([
    [point(first, true), null],
    [multi, empty, truncated]
  ]);
  const attributes = column(['population'], 'INT32', 1, 0, [
    dataPage(0, 3, 2, block([word(2, true), word(-11, true)]), [1, 0, 1]),
    dataPage(1, 2, 2, block([word(0, true), word(29, true)]), [1, 1])
  ]);
  return {
    batch: pageBatch([sources, attributes]),
    geo: geoMetadata('WKB', ['Point', 'MultiPoint']),
    expected: normalizeExpectedGeoParquetRows([
      {points: [first]},
      null,
      {points: [second, third]},
      {points: []},
      false
    ])
  };
}

export function fourWKBPointsFixture() {
  const points: readonly Coordinate[] = [
    [0, 0],
    [3, 0],
    [1, 1],
    [-3, 0]
  ];
  return {
    batch: pageBatch([wkbColumn([points.map(coordinate => point(coordinate, true))], false)]),
    geo: geoMetadata('WKB', ['Point']),
    expected: normalizeExpectedGeoParquetRows(points.map(coordinate => ({points: [coordinate]})))
  };
}

export function singleWKBPointFixture() {
  return {
    batch: pageBatch([wkbColumn([[point([2, 3], true)]], false)]),
    geo: geoMetadata('WKB', ['Point']),
    expected: normalizeExpectedGeoParquetRows([{points: [[2, 3]]}])
  };
}

export function wkbEmptyMemberFixture() {
  const member = point([5, 7], true);
  const empty = point([Number.NaN, Number.NaN], true);
  const multi = geometry(4, true, block([word(2, true), empty, member]));
  return {
    batch: pageBatch([wkbColumn([[multi, empty, member]], false)]),
    geo: geoMetadata('WKB', ['Point', 'MultiPoint']),
    expected: normalizeExpectedGeoParquetRows([false, {points: []}, {points: [[5, 7]]}])
  };
}

export function polygonFixture() {
  const shell: Line = [
    [0, 0],
    [8, 0],
    [0, 8],
    [0, 0]
  ];
  const hole: Line = [
    [1, 1],
    [1, 2],
    [2, 1],
    [1, 1]
  ];
  const separate: Line = [
    [10, 2],
    [12, 2],
    [10, 5],
    [10, 2]
  ];
  const multi = geometry(
    6,
    true,
    block([word(2, true), polygon([shell, hole], false), polygon([separate], true)])
  );
  return {
    batch: pageBatch([wkbColumn([[multi, null, polygon([], false)]])]),
    geo: geoMetadata('WKB', ['Polygon', 'MultiPolygon'], {id: {authority: 'EPSG', code: 32633}}),
    expected: normalizeExpectedGeoParquetRows([
      {polygons: [[shell, hole], [separate]]},
      null,
      {polygons: [[]]}
    ])
  };
}

export function wkbLineFixture() {
  const first: Line = [
    [-2, 3],
    [4, -5]
  ];
  const last: Line = [
    [7, 10],
    [8, 11],
    [12, -13]
  ];
  const line = (vertices: Line, littleEndian: boolean) =>
    geometry(
      2,
      littleEndian,
      block([word(vertices.length, littleEndian), scalars(vertices.flat(), littleEndian)])
    );
  const multi = geometry(5, true, block([word(2, true), line([], false), line(last, false)]));
  return {
    batch: pageBatch([wkbColumn([[line(first, true), multi]], false)]),
    geo: geoMetadata('WKB', ['LineString', 'MultiLineString']),
    expected: normalizeExpectedGeoParquetRows([{lines: [first]}, {lines: [[], last]}])
  };
}

export function nativeLineFixture(
  mode: 'v1-continuation' | 'v1-mismatch' | 'v2-boundary' | 'v2-continuation' = 'v1-continuation'
) {
  const definitions = [3, 3, 3, 2, 0, 1, 3, 3];
  const repetitions = [0, 2, 2, 1, 0, 0, 0, 2];
  const firstLine: Line = [
    [-2, 7],
    [1, 9],
    [4, 11]
  ];
  const lastLine: Line = [
    [8, 1],
    [13, 3]
  ];
  const vertices = [...firstLine, ...lastLine];
  const split = mode === 'v2-boundary' ? 4 : 2;
  const firstPhysicalCount = definitions.slice(0, split).filter(level => level === 3).length;
  const pageType = mode.startsWith('v1') ? 'data-v1' : 'data-v2';
  const leaves = (index: 0 | 1, name: string) => {
    const coordinates = vertices.map(vertex => vertex[index]);
    const secondRepetitions = repetitions.slice(split);
    if (mode === 'v1-mismatch' && index === 1) secondRepetitions[0] = 1;
    return column(['geometry', 'list', 'element', 'list', 'element', name], 'DOUBLE', 3, 2, [
      dataPage(
        0,
        split,
        firstPhysicalCount,
        scalars(coordinates.slice(0, firstPhysicalCount), true),
        definitions.slice(0, split),
        repetitions.slice(0, split),
        pageType
      ),
      dataPage(
        1,
        definitions.length - split,
        vertices.length - firstPhysicalCount,
        scalars(coordinates.slice(firstPhysicalCount), true),
        definitions.slice(split),
        secondRepetitions,
        pageType
      )
    ]);
  };
  return {
    batch: pageBatch([leaves(0, 'x'), leaves(1, 'y')]),
    geo: geoMetadata('multilinestring', ['MultiLineString'], null),
    expected: normalizeExpectedGeoParquetRows([
      {lines: [firstLine, []]},
      null,
      {lines: []},
      {lines: [lastLine]}
    ])
  };
}

export function nativeSingleLineFixture(badCoordinates = false) {
  const line: Line = badCoordinates
    ? [
        [Number.POSITIVE_INFINITY, 5],
        [Number.NaN, 10],
        [3, 11]
      ]
    : [
        [0, 7],
        [1, 10],
        [3, 11]
      ];
  const leaves = (axis: 0 | 1, name: string) =>
    column(['geometry', 'list', 'element', name], 'DOUBLE', 1, 1, [
      dataPage(
        0,
        3,
        3,
        scalars(
          line.map(vertex => vertex[axis]),
          true
        ),
        [1, 1, 1],
        [0, 1, 1]
      )
    ]);
  return {
    batch: pageBatch([leaves(0, 'x'), leaves(1, 'y')]),
    geo: geoMetadata('linestring', ['LineString']),
    expected: normalizeExpectedGeoParquetRows([badCoordinates ? false : {lines: [line]}])
  };
}

export function nativeMalformedMultiPointFixture(reason: 'null-parent' | 'empty-member') {
  const leaves = (coordinate: number, name: string) => {
    const emptyMember = reason === 'empty-member';
    const values = scalars(emptyMember ? [Number.NaN, coordinate] : [coordinate], true);
    return column(['geometry', 'list', 'element', name], 'DOUBLE', 2, 1, [
      dataPage(0, 2, emptyMember ? 2 : 1, values, emptyMember ? [2, 2] : [0, 2], [0, 1])
    ]);
  };
  return {
    batch: pageBatch([leaves(5, 'x'), leaves(7, 'y')]),
    geo: geoMetadata('multipoint', ['MultiPoint']),
    expected: normalizeExpectedGeoParquetRows([false])
  };
}

export function nativeDictionaryFixture(dictionaryIndex: 0 | 1) {
  const dictionary = {...dataPage(-1, 1, 1, scalars([0], true)), type: 'dictionary' as const};
  const encodedIndices = Uint8Array.of(1, 2, dictionaryIndex);
  const xPage = {...dataPage(0, 1, 1, encodedIndices), encoding: 'RLE_DICTIONARY'};
  return {
    batch: pageBatch([
      {...column(['geometry', 'x'], 'DOUBLE', 0, 0, [xPage]), dictionary},
      column(['geometry', 'y'], 'DOUBLE', 0, 0, [dataPage(0, 1, 1, scalars([7], true))])
    ]),
    geo: geoMetadata('point', ['Point']),
    expected: normalizeExpectedGeoParquetRows([{points: [[0, 7]]}])
  };
}

export function nativePointFixture() {
  const first = [5.25, -13] as const;
  const last = [18, 31] as const;
  const leaves = (coordinate: 0 | 1, name: string) =>
    column(['geometry', name], 'DOUBLE', 1, 0, [
      dataPage(
        0,
        4,
        3,
        scalars([first[coordinate], Number.NaN, last[coordinate]], true),
        [1, 0, 1, 1]
      )
    ]);
  return {
    batch: pageBatch([leaves(0, 'x'), leaves(1, 'y')]),
    geo: geoMetadata('point', ['Point']),
    expected: normalizeExpectedGeoParquetRows([
      {points: [first]},
      null,
      {points: []},
      {points: [last]}
    ])
  };
}

export function nativePolygonFixture() {
  const shell: Line = [
    [0, 0],
    [8, 0],
    [0, 8],
    [0, 0]
  ];
  const hole: Line = [
    [1, 1],
    [1, 2],
    [2, 1],
    [1, 1]
  ];
  const leaves = (coordinate: 0 | 1, name: string) =>
    column(['geometry', 'list', 'element', 'list', 'element', name], 'DOUBLE', 3, 2, [
      dataPage(
        0,
        10,
        8,
        scalars(
          [...shell, ...hole].map(vertex => vertex[coordinate]),
          true
        ),
        [3, 3, 3, 3, 3, 3, 3, 3, 1, 0],
        [0, 2, 2, 2, 1, 2, 2, 2, 0, 0]
      )
    ]);
  return {
    batch: pageBatch([leaves(0, 'x'), leaves(1, 'y')]),
    geo: geoMetadata('polygon', ['Polygon']),
    expected: normalizeExpectedGeoParquetRows([{polygons: [[shell, hole]]}, {polygons: [[]]}, null])
  };
}
