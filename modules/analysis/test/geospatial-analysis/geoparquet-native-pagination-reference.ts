// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  LoadersGLParquetEncodedColumnChunk,
  LoadersGLParquetEncodedPage,
  LoadersGLParquetEncodedPageBatch
} from '@luma.gl/graph/gpu-parse';
import type {GeoParquetPageSource} from '../../src/geospatial-analysis/geoparquet-table/geoparquet-file';
import {FILE_CRS, FILE_EPOCH} from './geoparquet-file-reference';

type Point = readonly [number, number];
type Row = {point: Point | null; population: number | null};
type RowGroup = {index: number; rowOffset: number; rowCount: number};
type NativePointBatch = LoadersGLParquetEncodedPageBatch & {rowGroup: RowGroup};
type FixtureOptions = {
  requiredRoot?: boolean;
  unsupported?: 'optional-y' | 'optional-xy' | 'z';
  oneSidedNaN?: 'x' | 'y';
};

export const NATIVE_POINT_GEO = JSON.stringify({
  version: '1.1.0',
  primary_column: 'shape',
  columns: {
    shape: {
      encoding: 'point',
      geometry_types: ['Point'],
      crs: FILE_CRS,
      edges: 'spherical',
      epoch: FILE_EPOCH
    }
  }
});

const groups: readonly (readonly Row[])[] = [
  [
    {point: [1 / 3, -0], population: null},
    {point: null, population: -17},
    {point: null, population: 0},
    {point: [NaN, NaN], population: 51},
    {point: [7.25, -13.125], population: 54},
    {point: [0.1, 20.5], population: null}
  ],
  [
    {point: null, population: 6},
    {point: [52, 1 / 7], population: null},
    {point: [-0, 19.5], population: -8},
    {point: [NaN, NaN], population: 15},
    {point: null, population: null},
    {point: [-77.125, -2.25], population: 21}
  ]
];

function encodePage(
  slots: readonly (number | null)[],
  pageOrdinal: number,
  physicalType: 'DOUBLE' | 'INT32',
  optional: boolean,
  byteStreamSplit: boolean
): LoadersGLParquetEncodedPage {
  const values = slots.filter(value => value !== null);
  const width = physicalType === 'DOUBLE' ? 8 : 4;
  // A single hybrid bit-packed group (8 slots, one bit per definition) suffices for each fixture.
  const definitions = optional
    ? Uint8Array.of(
        3,
        slots.reduce<number>((mask, value, index) => mask | (value === null ? 0 : 1 << index), 0)
      )
    : new Uint8Array(0);
  const packed = new Uint8Array(values.length * width);
  const words = new DataView(packed.buffer);
  values.forEach((value, index) => {
    if (physicalType === 'DOUBLE') words.setFloat64(index * width, value, true);
    else words.setInt32(index * width, value, true);
  });
  const split = byteStreamSplit && packed.length > 0;
  const data = new Uint8Array(definitions.length + packed.length);
  data.set(definitions);
  if (split) {
    for (let lane = 0; lane < width; lane++) {
      for (let index = 0; index < values.length; index++) {
        data[definitions.length + lane * values.length + index] = packed[index * width + lane];
      }
    }
  } else {
    data.set(packed, definitions.length);
  }
  return {
    type: 'data-v2',
    pageOrdinal,
    encoding: split ? 'BYTE_STREAM_SPLIT' : 'PLAIN',
    compression: 'UNCOMPRESSED',
    compressionState: 'decompressed',
    valueCount: slots.length,
    nonNullValueCount: values.length,
    data,
    compressedByteLength: data.length,
    uncompressedByteLength: data.length,
    definitionLevelEncoding: optional ? 'RLE' : undefined,
    definitionLevels: optional ? {byteOffset: 0, byteLength: definitions.length} : undefined,
    values: {byteOffset: definitions.length, byteLength: packed.length}
  };
}

function encodeColumn(
  path: readonly string[],
  slots: readonly (number | null)[],
  pageLengths: readonly number[],
  physicalType: 'DOUBLE' | 'INT32',
  optional: boolean,
  byteStreamSplit = false
): LoadersGLParquetEncodedColumnChunk {
  let start = 0;
  const pages = pageLengths.map((length, pageOrdinal) => {
    const page = encodePage(
      slots.slice(start, start + length),
      pageOrdinal,
      physicalType,
      optional,
      byteStreamSplit
    );
    start += length;
    return page;
  });
  return {
    path,
    physicalType,
    maxDefinitionLevel: Number(optional),
    maxRepetitionLevel: 0,
    compression: 'UNCOMPRESSED',
    valueCount: slots.length,
    pages
  };
}

function getGroupRows(groupIndex: number, options: FixtureOptions): readonly Row[] {
  const {requiredRoot, oneSidedNaN} = options;
  return groups[groupIndex].map<Row>((row, index) => {
    if (oneSidedNaN && index === 3) {
      return {...row, point: oneSidedNaN === 'x' ? [NaN, 7] : [7, NaN]};
    }
    if (requiredRoot && row.point === null) {
      return {...row, point: [10 * groupIndex + index, 25 - index]};
    }
    return row;
  });
}

export function makeNativePointBatch(
  groupIndex: number,
  staggered: boolean,
  options: FixtureOptions & {
    yDamage?: 'short-slots' | 'short-values' | 'shifted-null' | 'page-count' | 'aligned-prefix';
  } = {}
): NativePointBatch {
  const {requiredRoot = false, unsupported, yDamage} = options;
  const rows = getGroupRows(groupIndex, options);
  const xValues = rows.map(row => row.point?.[0] ?? null);
  const yValues = rows.map(row => row.point?.[1] ?? null);
  const aligned = [3, 3];
  let xPageLengths = staggered ? (groupIndex === 0 ? [2, 1, 3] : [3, 3]) : aligned;
  let yPageLengths = staggered ? (groupIndex === 0 ? [4, 2] : [1, 1, 4]) : aligned;
  if (yDamage === 'short-slots') {
    yValues.pop();
    yPageLengths = [4, 1];
  } else if (yDamage === 'short-values') {
    yValues[0] = null;
  } else if (yDamage === 'shifted-null') {
    [yValues[0], yValues[1]] = [yValues[1], yValues[0]];
  } else if (yDamage === 'page-count') {
    xValues[2] = 22;
    yValues[2] = 31;
    yPageLengths = [2, 2, 2];
  } else if (yDamage === 'aligned-prefix') {
    xValues.splice(0, 4, 52, 53, null, null);
    yValues.splice(0, 4, null, null, 19, 20);
    xPageLengths = [2, 2, 2];
    yPageLengths = xPageLengths;
  }
  let yColumn = encodeColumn(['shape', 'y'], yValues, yPageLengths, 'DOUBLE', !requiredRoot, true);
  if (yDamage === 'page-count') {
    // X presence starts [1,0 | 1,1]. Advertised Y counts remain [1,2], but actual Y
    // presence starts [1,1 | 0,1]. Both jointly present slots gather in range.
    yColumn = {
      ...yColumn,
      pages: yColumn.pages.map((page, index) => {
        const data = page.data.slice();
        if (index < 2) data[1] ^= index === 0 ? 0b0010 : 0b0001;
        return {...page, data};
      })
    };
  }
  const columns = [
    encodeColumn(['shape', 'x'], xValues, xPageLengths, 'DOUBLE', !requiredRoot),
    yColumn,
    encodeColumn(
      ['population'],
      rows.map(row => row.population),
      [1, 5],
      'INT32',
      true
    )
  ];
  if (unsupported === 'z') {
    columns.push(encodeColumn(['shape', 'z'], xValues, xPageLengths, 'DOUBLE', !requiredRoot));
  }
  return {
    shape: 'parquet-encoded-pages',
    projectedColumns: ['shape', 'population'],
    filterColumns: [],
    rowGroup: {index: groupIndex, rowOffset: groupIndex * rows.length, rowCount: rows.length},
    columns
  };
}

/** A stub of the loaders.gl page-source boundary with independent physical page cuts. */
export function makeNativePointSource(
  staggered: boolean,
  options: FixtureOptions = {},
  batches = groups.map((_, index) => makeNativePointBatch(index, staggered, options))
): GeoParquetPageSource {
  const rowGroups = groups.map((rows, index) => ({
    index,
    rowOffset: index * rows.length,
    rowCount: rows.length
  }));
  return {
    async getMetadata() {
      return {
        keyValueMetadata: {geo: NATIVE_POINT_GEO},
        rowCount: rowGroups.reduce((sum, group) => sum + group.rowCount, 0),
        rowGroups,
        formatSpecificMetadata: {
          schema: [
            {name: 'schema', num_children: 2},
            {
              name: 'shape',
              repetition_type:
                options.requiredRoot || options.unsupported === 'optional-xy' ? 0 : 1,
              num_children: options.unsupported === 'z' ? 3 : 2
            },
            {name: 'x', type: 5, repetition_type: options.unsupported === 'optional-xy' ? 1 : 0},
            {
              name: 'y',
              type: 5,
              repetition_type:
                options.unsupported === 'optional-y' || options.unsupported === 'optional-xy'
                  ? 1
                  : 0
            },
            ...(options.unsupported === 'z' ? [{name: 'z', type: 5, repetition_type: 0}] : []),
            {name: 'population', type: 1, repetition_type: 1}
          ]
        }
      };
    },
    async *readPages() {
      yield* batches;
    },
    async close() {}
  };
}

/** Oracle over logical rows, independent of definitions, page layouts and GPU gathers. */
export function referenceNativePointGroup(groupIndex: number, options: FixtureOptions = {}) {
  const rows = getGroupRows(groupIndex, options);
  const positions: number[] = [];
  const featureOffsets = [0];
  let invalidCount = 0;
  for (const {point} of rows) {
    if (point !== null && !point.every(Number.isNaN)) {
      const rounded = point.map(Math.fround);
      if (rounded.every(Number.isFinite)) positions.push(...rounded);
      else invalidCount++;
    }
    featureOffsets.push(positions.length / 2);
  }
  const complete = invalidCount === 0;
  return {
    positions: complete ? Array.from(new Uint32Array(Float32Array.from(positions).buffer)) : [],
    featureOffsets: complete ? featureOffsets : featureOffsets.fill(0),
    sourceFeatureRows: rows.map((_, index) => index),
    validity: rows.map(row => Number(complete && row.point !== null)),
    population: rows.map(row => (row.population ?? 0) >>> 0),
    populationValidity: rows.map(row => Number(row.population !== null)),
    populationComplete: [1],
    complete: [Number(complete)],
    invalidCount: [invalidCount],
    layoutInvalid: [0],
    vertexCount: [complete ? positions.length / 2 : 0]
  };
}
