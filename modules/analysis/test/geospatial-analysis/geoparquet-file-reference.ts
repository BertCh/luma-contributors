// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {ParquetSource, ParquetWriter} from '@loaders.gl/tables/parquet/bundled';
import type {LoadersGLParquetEncodedPageBatch} from '@luma.gl/graph/gpu-parse';
import * as arrow from 'apache-arrow';

export const FILE_EPOCH = 2021.75;
export const FILE_CRS = {
  type: 'GeographicCRS',
  name: 'ITRF2014',
  datum: {
    type: 'DynamicGeodeticReferenceFrame',
    name: 'International Terrestrial Reference Frame 2014',
    frame_reference_epoch: 2010,
    ellipsoid: {
      name: 'GRS 1980',
      semi_major_axis: 6378137,
      inverse_flattening: 298.257222101
    }
  },
  coordinate_system: {
    subtype: 'ellipsoidal',
    axis: [
      {name: 'Geodetic latitude', abbreviation: 'Lat', direction: 'north', unit: 'degree'},
      {name: 'Geodetic longitude', abbreviation: 'Lon', direction: 'east', unit: 'degree'}
    ]
  }
};

export const FILE_GEO = JSON.stringify({
  version: '1.1.0',
  primary_column: 'shape',
  columns: {shape: {encoding: 'WKB', geometry_types: ['Point'], crs: FILE_CRS, epoch: FILE_EPOCH}}
});

function writePoint(longitude: number, latitude: number, littleEndian = true) {
  const bytes = new Uint8Array(21);
  bytes[0] = Number(littleEndian);
  const view = new DataView(bytes.buffer);
  view.setUint32(1, 1, littleEndian);
  view.setFloat64(5, longitude, littleEndian);
  view.setFloat64(13, latitude, littleEndian);
  return bytes;
}

/** Writes an actual file with two groups through the public loaders.gl writer. */
export async function makeGeoParquetTestFile({
  geometryEncoding = 'PLAIN',
  useDataPageV2 = true,
  geo = FILE_GEO,
  invalidLastPoint = false,
  unsignedPopulation = false,
  firstPoint = [14.25, -7.5]
}: {
  geometryEncoding?: 'PLAIN' | 'DELTA_BYTE_ARRAY';
  useDataPageV2?: boolean;
  geo?: string;
  invalidLastPoint?: boolean;
  unsignedPopulation?: boolean;
  firstPoint?: readonly [number, number];
} = {}): Promise<Uint8Array<ArrayBuffer>> {
  const rows = new arrow.Table({
    shape: arrow.vectorFromArray(
      [
        writePoint(...firstPoint),
        null,
        writePoint(1 / 3, 26.125, false),
        writePoint(NaN, NaN),
        writePoint(invalidLastPoint ? Infinity : -4.5, 13.75),
        null
      ],
      new arrow.Binary()
    ),
    population: unsignedPopulation
      ? arrow.vectorFromArray([4294967295, 0, null, 4001, null, 9], new arrow.Uint32())
      : arrow.vectorFromArray([-17, 0, null, 4001, null, -9], new arrow.Int32()),
    measurement: arrow.vectorFromArray([null, -0.5, 0, 7.25, null, -13.5], new arrow.Float32()),
    label: arrow.vectorFromArray(['north', 'east', 'south', 'west', 'up', 'down'], new arrow.Utf8())
  });
  const fileSchema = new arrow.Schema(rows.schema.fields, new Map([['geo', geo]]));
  return new Uint8Array(
    await ParquetWriter.encode(new arrow.Table(fileSchema, rows.batches), {
      parquet: {
        rowGroupSize: 3,
        pageSize: 3,
        useDataPageV2,
        dictionary: false,
        columnEncodings: {
          shape: geometryEncoding,
          population: 'PLAIN',
          measurement: 'BYTE_STREAM_SPLIT',
          label: 'DELTA_BYTE_ARRAY'
        }
      }
    })
  );
}

/** A fixed legacy framed input with the same output as the complete file. */
export function makeLegacyGeoParquetFrame(rowGroupIndex: number): LoadersGLParquetEncodedPageBatch {
  const secondGroup = rowGroupIndex === 1;
  const points = secondGroup
    ? [writePoint(NaN, NaN), writePoint(-4.5, 13.75)]
    : [writePoint(14.25, -7.5), writePoint(1 / 3, 26.125, false)];
  const wkb = new Uint8Array(50);
  const wkbView = new DataView(wkb.buffer);
  wkbView.setUint32(0, 21, true);
  wkbView.setUint32(25, 21, true);
  wkb.set(points[0], 4);
  wkb.set(points[1], 29);
  const signed = new Uint8Array(8);
  const signedView = new DataView(signed.buffer);
  signedView.setInt32(0, secondGroup ? 4001 : -17, true);
  signedView.setInt32(4, secondGroup ? -9 : 0, true);
  const floating = new Uint8Array(8);
  const floatingView = new DataView(floating.buffer);
  floatingView.setFloat32(0, secondGroup ? 7.25 : -0.5, true);
  floatingView.setFloat32(4, secondGroup ? -13.5 : 0, true);

  const column = (name: string, physicalType: string, mask: number, values: Uint8Array) => {
    const data = new Uint8Array(2 + values.byteLength);
    // One hybrid bit-packed run of eight bits with three live slots.
    data.set([3, mask]);
    data.set(values, 2);
    return {
      path: [name],
      physicalType,
      maxRepetitionLevel: 0,
      maxDefinitionLevel: 1,
      compression: 'UNCOMPRESSED',
      valueCount: 3,
      pages: [
        {
          type: 'data-v2' as const,
          pageOrdinal: 0,
          valueCount: 3,
          nonNullValueCount: 2,
          encoding: 'PLAIN',
          compression: 'UNCOMPRESSED',
          compressionState: 'decompressed' as const,
          data,
          compressedByteLength: data.length,
          uncompressedByteLength: data.length,
          definitionLevelEncoding: 'RLE',
          definitionLevels: {byteOffset: 0, byteLength: 2},
          values: {byteOffset: 2, byteLength: values.byteLength}
        }
      ]
    };
  };

  return {
    shape: 'parquet-encoded-pages',
    rowGroup: {},
    filterColumns: [],
    projectedColumns: ['shape', 'population', 'measurement'],
    columns: [
      column('shape', 'BYTE_ARRAY', secondGroup ? 0b011 : 0b101, wkb),
      column('population', 'INT32', secondGroup ? 0b101 : 0b011, signed),
      column('measurement', 'FLOAT', secondGroup ? 0b101 : 0b110, floating)
    ]
  };
}

export function openGeoParquetTestSource(file: Blob): ParquetSource {
  return new ParquetSource(file, {core: {worker: false}, parquet: {preserveBinary: true}});
}

type ReadParquet = (bytes: Uint8Array) => {intoIPCStream(): Uint8Array};

/** parquet-wasm reads the full file through Rust/Arrow independently of the loaders.gl framing. */
export function decodeGeoParquetReference(bytes: Uint8Array, readParquet: ReadParquet) {
  const decoded = arrow.tableFromIPC(readParquet(bytes).intoIPCStream());
  const geo = decoded.schema.metadata.get('geo');
  if (geo === undefined) throw new Error('Independent decoder did not return GeoParquet metadata');
  const metadata = JSON.parse(geo) as {columns: {shape: {crs: unknown; epoch: number}}};

  const geometryColumn = decoded.getChild('shape');
  const population = decoded.getChild('population');
  const measurement = decoded.getChild('measurement');
  if (!geometryColumn || !population || !measurement) throw new Error('Missing reference column');

  return {
    metadata: metadata.columns.shape,
    rows: Array.from({length: decoded.numRows}, (_, row) => ({
      geometry: readPoint(geometryColumn.get(row)),
      population: readScalar(population.get(row)),
      measurement: readScalar(measurement.get(row))
    }))
  };
}

function readScalar(value: unknown): number | null {
  if (value === null || typeof value === 'number') return value;
  throw new Error('Reference scalar must be numeric or null');
}

/** The three distinct cases are a null feature, an empty Point, and an XY Point. */
function readPoint(value: unknown): readonly number[] | null {
  if (value === null) return null;
  if (!(value instanceof Uint8Array) || value.length !== 21 || value[0] > 1) {
    throw new Error('Reference WKB must be one complete XY Point');
  }
  const bytes = new DataView(value.buffer, value.byteOffset, value.byteLength);
  const littleEndian = value[0] === 1;
  if (bytes.getUint32(1, littleEndian) !== 1) throw new Error('Reference WKB type must be Point');
  const longitude = bytes.getFloat64(5, littleEndian);
  const latitude = bytes.getFloat64(13, littleEndian);
  if (Number.isNaN(longitude) && Number.isNaN(latitude)) return [];
  if (!Number.isFinite(longitude) || !Number.isFinite(latitude)) {
    throw new Error('Reference Point must contain two finite coordinates or be empty');
  }
  return [Math.fround(longitude), Math.fround(latitude)];
}

export function packGeoParquetGroupReference(
  fileRows: ReturnType<typeof decodeGeoParquetReference>['rows'],
  rowOffset: number,
  rowCount: number
) {
  const rows = fileRows.slice(rowOffset, rowOffset + rowCount);
  const positions: number[] = [];
  const featureOffsets = [0];
  for (const row of rows) {
    if (row.geometry) positions.push(...row.geometry);
    featureOffsets.push(positions.length / 2);
  }
  return {
    positions,
    featureOffsets,
    validity: rows.map(row => Number(row.geometry !== null)),
    sourceFeatureRows: rows.map((_, index) => index),
    population: rows.map(row => row.population ?? 0),
    populationValidity: rows.map(row => Number(row.population !== null)),
    measurement: rows.map(row => row.measurement ?? 0),
    measurementValidity: rows.map(row => Number(row.measurement !== null))
  };
}
