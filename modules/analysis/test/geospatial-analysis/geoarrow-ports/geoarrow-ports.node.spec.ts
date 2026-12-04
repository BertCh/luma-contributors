// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import * as arrow from 'apache-arrow';
import {spawnSync} from 'node:child_process';
import {fileURLToPath} from 'node:url';
import {Buffer} from '@luma.gl/core';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {readParquet} from 'parquet-wasm/node';
import {describe, expect, it} from 'vitest';
import {
  exportGeoArrowResult,
  prepareGeoArrowGeometryPort as preparePublicGeoArrowGeometryPort,
  readGeoParquetGeometryMetadata,
  type GeoArrowHostGeometryPort
} from '../../../src/geospatial-analysis/index';
import {readPackedBuffer} from '../../../src/analysis-core/kernels/packed-readback';
import {
  materializeGeoArrowGeometryPort,
  materializeGPUGeoArrowGeometryPort,
  prepareGeoArrowGeometryPort,
  uploadGeoArrowGeometryPort,
  type GeoArrowGeometryReadback
} from '../../../src/geospatial-analysis/geoarrow-ports/index';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {
  FEATURE_OFFSETS,
  LINE_TYPE,
  METADATA,
  MULTILINE_TYPE,
  ORIGIN,
  POINT_TYPE,
  POLYGON_OFFSETS,
  POLYGON_ROWS,
  POLYGON_TYPE,
  RELATIVE_POSITIONS,
  RING_OFFSETS,
  SOURCE_ROWS,
  VALIDITY,
  geometryTable,
  readReferenceRows,
  slicedMultipolygonFixture
} from './geoarrow-port-reference';

const oraclePython = process.env['LUMA_GEOARROW_ORACLE_PYTHON'];
const provenance = {
  sourceDatasetIds: ['geoarrow-port-test'],
  computationRecord: {id: 'round-trip', runId: 'test'}
};

it('queues direct WebGPU reads by native handle, releases failures, and leaves other handles independent', async () => {
  const sharedHandle = {};
  const calls: string[] = [];
  let releaseFirst!: () => void;
  const firstPending = new Promise<void>(resolve => {
    releaseFirst = resolve;
  });
  function buffer(name: string, handle: object, wait: () => Promise<void>): Buffer {
    return {
      id: name,
      handle,
      usage: Buffer.MAP_READ,
      device: {type: 'webgpu'},
      byteLength: 4,
      async mapAndReadAsync(read: (bytes: ArrayBuffer, lifetime: 'mapped') => unknown) {
        calls.push(name);
        await wait();
        return read(Uint32Array.of(7).buffer, 'mapped');
      }
    } as unknown as Buffer;
  }
  const failed = readPackedBuffer(
    buffer('first', sharedHandle, async () => {
      await firstPending;
      throw new Error('read failed');
    }),
    0,
    'uint32',
    1
  ).catch((error: unknown) => error);
  const queued = readPackedBuffer(
    buffer('queued', sharedHandle, async () => {}),
    0,
    'uint32',
    1
  );
  const independent = readPackedBuffer(
    buffer('other', {}, async () => {}),
    0,
    'uint32',
    1
  );
  await Promise.resolve();
  try {
    expect(calls).toEqual(['first', 'other']);
  } finally {
    releaseFirst();
  }
  expect(await failed).toEqual(new Error('read failed'));
  expect(await queued).toEqual(Uint32Array.of(7));
  expect(await independent).toEqual(Uint32Array.of(7));
  expect(calls).toEqual(['first', 'other', 'queued']);
});

it.runIf(Boolean(oraclePython))('validates production Arrow IPC with PyArrow and GeoPandas', () => {
  const packed = prepareGeoArrowGeometryPort(slicedMultipolygonFixture(), {
    localOrigin: ORIGIN,
    sourceRowOffset: 42
  });
  const ipc = arrow.tableToIPC(materializeGeoArrowGeometryPort(packed).table, 'stream');
  const oracle = fileURLToPath(new URL('./geoarrow_port_oracle.py', import.meta.url));
  const result = spawnSync(oraclePython!, [oracle, '--ipc', '-'], {
    input: ipc,
    encoding: 'utf8',
    timeout: 30_000
  });
  if (result.error) throw result.error;
  expect(result.status, result.stderr).toBe(0);
});

describe('GeoArrow geometry port preparation', () => {
  it('rejects mixed physical XY and XYZ chunks under the same declared table schema', () => {
    const xyz = new arrow.FixedSizeList(3, new arrow.Field('xyz', new arrow.Float64(), false));
    const xyzLineType = new arrow.List(new arrow.Field('vertices', xyz, false));
    const first = arrow.vectorFromArray(
      [
        [
          [1, 2],
          [3, 4]
        ]
      ],
      LINE_TYPE
    );
    const second = arrow.vectorFromArray(
      [
        [
          [10, 20, 30],
          [40, 50, 60]
        ]
      ],
      xyzLineType
    );
    const table = geometryTable('geoarrow.linestring', [first, second]);
    expect(table.getChild('shape')!.data[1].children[0].type.toString()).toBe(xyz.toString());
    expect(() => preparePublicGeoArrowGeometryPort(table)).toThrow(
      'prepareGeoArrowGeometryPort geometryColumn must have native XY float32 or float64 list/coordinate storage at physical chunk 1'
    );
  });
  it('packs two sliced chunks without shifting rows, edges, holes or null bits', () => {
    const frame = {
      id: 'survey-rectangle',
      kind: 'crs' as const,
      crs: 'EPSG:3857',
      anchor: 'relative-origin' as const,
      origin: [ORIGIN[0], ORIGIN[1]] as [number, number]
    };
    const input = slicedMultipolygonFixture();
    const data = prepareGeoArrowGeometryPort(input, {frame, sourceRowOffset: 42});
    expect(data.geometry.kind).toBe('polygons');
    if (data.geometry.kind !== 'polygons') throw new Error('Expected polygon geometry port');
    expect(Array.from(data.geometry.positions)).toEqual(RELATIVE_POSITIONS);
    expect(Array.from(data.geometry.featureOffsets)).toEqual(FEATURE_OFFSETS);
    expect(Array.from(data.geometry.polygonOffsets)).toEqual(POLYGON_OFFSETS);
    expect(Array.from(data.geometry.ringOffsets)).toEqual(RING_OFFSETS);
    expect(Array.from(data.validity)).toEqual(VALIDITY);
    expect(Array.from(data.sourceFeatureRows)).toEqual(SOURCE_ROWS);
    expect(data.frame).toEqual({metadata: METADATA, spatialFrame: frame, localOrigin: ORIGIN});
    expect(data.precision).toEqual({
      roundedCoordinateCount: 0,
      collapsedPositionCount: 0,
      maximumLocalError: 0,
      maximumAbsoluteError: 0
    });
    frame.origin[0] = 1;
    expect(data.frame.spatialFrame?.origin).toEqual(ORIGIN);
    expect(readReferenceRows(input, 'shape')).toEqual(POLYGON_ROWS);

    const result = materializeGeoArrowGeometryPort(data);
    const roundTrip = arrow.tableFromIPC(arrow.tableToIPC(result.table, 'stream'));
    expect(readReferenceRows(roundTrip)).toEqual(POLYGON_ROWS);
    expect(Array.from(roundTrip.getChild('sourceFeatureRows')!)).toEqual(SOURCE_ROWS);
    const field = roundTrip.schema.fields[0];
    expect(field.metadata.get('ARROW:extension:name')).toBe('geoarrow.multipolygon');
    expect(JSON.parse(field.metadata.get('ARROW:extension:metadata')!)).toEqual(METADATA);
    expect(result.frame).toEqual(data.frame);
    expect(result.precision).toEqual(data.precision);
  });

  it('retains sliced separated Point empties and nulls at a binary64 origin', () => {
    const separated = new arrow.Struct([
      new arrow.Field('x', new arrow.Float64(), false),
      new arrow.Field('y', new arrow.Float64(), false)
    ]);
    const vector = arrow
      .vectorFromArray(
        [
          {x: 99, y: 99},
          {x: ORIGIN[0] + 0.25, y: ORIGIN[1] + 0.5},
          {x: NaN, y: NaN},
          null,
          {x: 99, y: 99}
        ],
        separated
      )
      .slice(1, 4);
    const data = prepareGeoArrowGeometryPort(geometryTable('geoarrow.point', [vector]), {
      localOrigin: ORIGIN
    });
    expect(Array.from(data.geometry.positions)).toEqual([0.25, 0.5, NaN, NaN, NaN, NaN]);
    expect(Array.from(data.validity)).toEqual([1, 1, 0]);
    const output = materializeGeoArrowGeometryPort(data);
    expect(readReferenceRows(output.table)).toEqual([
      [ORIGIN[0] + 0.25, ORIGIN[1] + 0.5],
      [NaN, NaN],
      null
    ]);
  });

  it('keeps an empty linestring part, an empty multilinestring and an Arrow null distinct', () => {
    const first = [
      [ORIGIN[0], ORIGIN[1]],
      [ORIGIN[0] + 2, ORIGIN[1] + 1]
    ];
    const second = [
      [ORIGIN[0] + 5, ORIGIN[1]],
      [ORIGIN[0] + 4, ORIGIN[1] - 1]
    ];
    const rows = [[first, [], second], [], null];
    const vector = arrow.vectorFromArray([[second], ...rows, [first]], MULTILINE_TYPE).slice(1, 4);
    const data = prepareGeoArrowGeometryPort(geometryTable('geoarrow.multilinestring', [vector]), {
      localOrigin: ORIGIN
    });
    if (data.geometry.kind !== 'lines') throw new Error('Expected line geometry port');
    expect(Array.from(data.geometry.featureOffsets!)).toEqual([0, 3, 3, 3]);
    expect(Array.from(data.geometry.lineOffsets)).toEqual([0, 2, 2, 4]);
    const result = materializeGeoArrowGeometryPort(data);
    expect(result.table.schema.fields[0].type.children[0].name).toBe('linestrings');
    expect(readReferenceRows(result.table)).toEqual(rows);
  });

  it('retains MultiPoint part rows and simple empty LineString and Polygon features', () => {
    const point = [2, 3];
    const emptyPoint = [NaN, NaN];
    const multipoints = [[point, emptyPoint], [], null, [[8, 4]]];
    const multipointType = new arrow.List(new arrow.Field('points', POINT_TYPE, false));
    const multi = prepareGeoArrowGeometryPort(
      geometryTable('geoarrow.multipoint', [arrow.vectorFromArray(multipoints, multipointType)])
    );
    expect(multi.geometry.featureOffsets).toEqual(Uint32Array.of(0, 2, 2, 2, 3));
    const output = materializeGeoArrowGeometryPort(multi);
    expect(output.table.schema.fields[0].type.children[0].name).toBe('points');
    expect(readReferenceRows(output.table)).toEqual(multipoints);

    const lines = [
      [
        [2, 3],
        [5, 7]
      ],
      [],
      null
    ];
    const line = prepareGeoArrowGeometryPort(
      geometryTable('geoarrow.linestring', [arrow.vectorFromArray(lines, LINE_TYPE)])
    );
    expect(line.geometry.featureOffsets).toBeUndefined();
    expect(readReferenceRows(materializeGeoArrowGeometryPort(line).table)).toEqual(lines);

    const polygons = [
      [
        [
          [0, 0],
          [2, 0],
          [0, 1],
          [0, 0]
        ]
      ],
      [],
      null
    ];
    const polygon = prepareGeoArrowGeometryPort(
      geometryTable('geoarrow.polygon', [arrow.vectorFromArray(polygons, POLYGON_TYPE)])
    );
    const outputPolygon = materializeGeoArrowGeometryPort(polygon);
    expect(outputPolygon.encoding).toBe('geoarrow.polygon');
    expect(readReferenceRows(outputPolygon.table)).toEqual(polygons);
  });

  it('reports actual scalar rounding and distinct coordinate collisions, excluding duplicates', () => {
    const vector = arrow.vectorFromArray(
      [
        [16777216, 0],
        [16777217, 0],
        [16777217, 0],
        [16777216, 0]
      ],
      POINT_TYPE
    );
    const table = geometryTable('geoarrow.point', [vector]);
    const result = prepareGeoArrowGeometryPort(table);
    expect(Array.from(result.geometry.positions)).toEqual([
      16777216, 0, 16777216, 0, 16777216, 0, 16777216, 0
    ]);
    expect(result.precision).toEqual({
      roundedCoordinateCount: 2,
      collapsedPositionCount: 1,
      maximumLocalError: 1,
      maximumAbsoluteError: 1
    });
    expect(() => prepareGeoArrowGeometryPort(table, {maximumAbsoluteError: 0.5})).toThrow(
      'prepareGeoArrowGeometryPort positions absolute error must be at most 0.5'
    );
  });

  it('normalizes declared WKT through loaders.gl and keeps original nulls', () => {
    const table = geometryTable('geoarrow.wkt', [
      arrow.vectorFromArray(['LINESTRING (1 3, 4 8)', null], new arrow.Utf8())
    ]);
    expect(() => prepareGeoArrowGeometryPort(table)).toThrow(
      'prepareGeoArrowGeometryPort encoding must select a native XY target'
    );
    const data = prepareGeoArrowGeometryPort(table, {encoding: 'geoarrow.linestring'});
    expect(Array.from(data.geometry.positions)).toEqual([1, 3, 4, 8]);
    expect(readReferenceRows(materializeGeoArrowGeometryPort(data).table)).toEqual([
      [
        [1, 3],
        [4, 8]
      ],
      null
    ]);
  });

  it('preserves valid WKT EMPTY and Arrow null and refuses an empty string with its source row', () => {
    const vector = arrow.vectorFromArray(['LINESTRING EMPTY', '', null], new arrow.Utf8());
    const options = {encoding: 'geoarrow.linestring' as const, sourceRowOffset: 72};
    expect(() =>
      prepareGeoArrowGeometryPort(geometryTable('geoarrow.wkt', [vector]), options)
    ).toThrow(
      'prepareGeoArrowGeometryPort geometryColumn conversion must preserve Arrow validity at source row 73'
    );
    const valid = arrow.vectorFromArray(['LINESTRING EMPTY', null], new arrow.Utf8());
    const packed = prepareGeoArrowGeometryPort(geometryTable('geoarrow.wkt', [valid]), options);
    expect(packed.validity).toEqual(Uint32Array.of(1, 0));
    expect(readReferenceRows(materializeGeoArrowGeometryPort(packed).table)).toEqual([[], null]);
  });

  it('reconciles field, file and caller CRS and exports a caller-only declaration', () => {
    const coordinates = arrow.vectorFromArray([[1, 2]], POINT_TYPE);
    const geographic = '{"crs":"EPSG:4326","crs_type":"authority_code"}';
    const frame = {id: 'projected', kind: 'crs' as const, crs: 'urn:ogc:def:crs:EPSG::3857'};
    expect(() =>
      prepareGeoArrowGeometryPort(geometryTable('geoarrow.point', [coordinates], geographic), {
        frame
      })
    ).toThrow('prepareGeoArrowGeometryPort frame.crs must agree');

    const projectedFooter = new Map([
      [
        'geo',
        JSON.stringify({
          primary_column: 'shape',
          columns: {shape: {encoding: 'point', crs: {id: {authority: 'EPSG', code: 3857}}}}
        })
      ]
    ]);
    expect(() =>
      prepareGeoArrowGeometryPort(
        geometryTable('geoarrow.point', [coordinates], geographic, projectedFooter)
      )
    ).toThrow(
      'prepareGeoArrowGeometryPort geometryColumn CRS declarations in the field and file metadata must agree'
    );
    expect(() =>
      prepareGeoArrowGeometryPort(
        geometryTable('geoarrow.point', [coordinates], '{}', projectedFooter),
        {frame}
      )
    ).not.toThrow();

    const onlyFrame = prepareGeoArrowGeometryPort(
      geometryTable('geoarrow.point', [coordinates], '{}'),
      {frame}
    );
    const output = materializeGeoArrowGeometryPort(onlyFrame);
    expect(
      JSON.parse(output.table.schema.fields[0].metadata.get('ARROW:extension:metadata')!)
    ).toEqual({crs: 'EPSG:3857', crs_type: 'authority_code'});
  });

  it('distinguishes an unknown GeoParquet CRS from the default and uses GeoArrow metadata conventions', () => {
    const coordinates = arrow.vectorFromArray([[1, 2]], POINT_TYPE);
    function prepare(crs?: null) {
      const footer = new Map([
        [
          'geo',
          JSON.stringify({
            primary_column: 'shape',
            columns: {shape: {encoding: 'point', edges: 'planar', crs}}
          })
        ]
      ]);
      return prepareGeoArrowGeometryPort(
        geometryTable('geoarrow.point', [coordinates], '{}', footer)
      );
    }
    const unknown = prepare(null);
    expect(unknown.frame.metadata).toEqual({crs: null, edges: 'planar'});
    expect(
      materializeGeoArrowGeometryPort(unknown).table.schema.fields[0].metadata.has(
        'ARROW:extension:metadata'
      )
    ).toBe(false);
    const defaulted = prepare();
    expect(defaulted.frame.metadata).toEqual({
      crs: 'OGC:CRS84',
      crs_type: 'authority_code',
      edges: 'planar'
    });
    expect(
      JSON.parse(
        materializeGeoArrowGeometryPort(defaulted).table.schema.fields[0].metadata.get(
          'ARROW:extension:metadata'
        )!
      )
    ).toEqual({crs: 'OGC:CRS84', crs_type: 'authority_code'});
  });

  it('normalizes a loader WKB Point declared only in GeoParquet schema metadata', () => {
    const wkb = new Uint8Array(21);
    const header = new DataView(wkb.buffer);
    header.setUint8(0, 1);
    header.setUint32(1, 1, true);
    header.setFloat64(5, 3.25, true);
    header.setFloat64(13, -8.5, true);
    const vector = arrow.vectorFromArray([wkb, null], new arrow.Binary());
    const field = new arrow.Field('wkb_geometry', vector.type, true);
    const schema = new arrow.Schema(
      [field],
      new Map([
        [
          'geo',
          JSON.stringify({
            primary_column: field.name,
            columns: {[field.name]: {encoding: 'WKB', geometry_types: ['Point'], epoch: 2020}}
          })
        ]
      ])
    );
    const batch = new arrow.RecordBatch(
      schema,
      arrow.makeData({
        type: new arrow.Struct(schema.fields),
        length: 2,
        children: [vector.data[0]]
      })
    );
    const data = prepareGeoArrowGeometryPort(new arrow.Table(schema, [batch]), {
      localOrigin: [3, -8],
      encoding: 'geoarrow.point'
    });
    expect(Array.from(data.geometry.positions)).toEqual([0.25, -0.5, NaN, NaN]);
    expect(data.frame.metadata).toEqual({
      crs: 'OGC:CRS84',
      crs_type: 'authority_code',
      epoch: 2020
    });
    expect(readReferenceRows(materializeGeoArrowGeometryPort(data).table)).toEqual([
      [3.25, -8.5],
      null
    ]);
  });

  it('packs a schema-only polygon table with a zero terminal at every offset level', () => {
    const input = slicedMultipolygonFixture();
    const data = prepareGeoArrowGeometryPort(new arrow.Table(input.schema, []));
    if (data.geometry.kind !== 'polygons') throw new Error('Expected polygon geometry port');
    expect(data.geometry.featureOffsets).toEqual(Uint32Array.of(0));
    expect(data.geometry.polygonOffsets).toEqual(Uint32Array.of(0));
    expect(data.geometry.ringOffsets).toEqual(Uint32Array.of(0));
    expect(materializeGeoArrowGeometryPort(data).table.numRows).toBe(0);
  });

  it('skips obscured child coordinates beneath a null feature', () => {
    const positions = arrow.vectorFromArray(
      [
        [NaN, 5],
        [2, 1],
        [5, 8]
      ],
      POINT_TYPE
    );
    const column = arrow.makeVector(
      arrow.makeData({
        type: LINE_TYPE,
        length: 2,
        valueOffsets: Int32Array.of(0, 1, 3),
        nullBitmap: Uint8Array.of(0b10),
        nullCount: 1,
        child: positions.data[0]
      })
    );
    const data = prepareGeoArrowGeometryPort(geometryTable('geoarrow.linestring', [column]));
    expect(data.validity).toEqual(Uint32Array.of(0, 1));
    expect(data.geometry.positions).toEqual(Float32Array.of(2, 1, 5, 8));
    expect(readReferenceRows(materializeGeoArrowGeometryPort(data).table)).toEqual([
      null,
      [
        [2, 1],
        [5, 8]
      ]
    ]);
  });

  it('rejects invalid construction options with the offending prop', () => {
    const table = slicedMultipolygonFixture();
    expect(() => prepareGeoArrowGeometryPort(table, {geometryColumn: 'missing'})).toThrow(
      'prepareGeoArrowGeometryPort geometryColumn must select'
    );
    expect(() => prepareGeoArrowGeometryPort(table, {sourceRowOffset: 0xffffffff})).toThrow(
      'prepareGeoArrowGeometryPort sourceRowOffset must be an integer in [0, 4294967291]'
    );
    expect(() => prepareGeoArrowGeometryPort(table, {sourceIds: Uint32Array.of(9)})).toThrow(
      'prepareGeoArrowGeometryPort sourceIds length must equal rowCount'
    );
    expect(() => prepareGeoArrowGeometryPort(table, {localOrigin: [NaN, 0]})).toThrow(
      'prepareGeoArrowGeometryPort localOrigin must contain two finite XY coordinates'
    );
    expect(() =>
      prepareGeoArrowGeometryPort(table, {
        frame: {id: 'absolute', kind: 'crs'},
        localOrigin: ORIGIN
      })
    ).toThrow('prepareGeoArrowGeometryPort frame must declare the same relative-origin');
    expect(() => prepareGeoArrowGeometryPort(table, {maximumAbsoluteError: -1})).toThrow(
      'prepareGeoArrowGeometryPort maximumAbsoluteError must be finite and nonnegative'
    );
    expect(() => prepareGeoArrowGeometryPort(table, {encoding: 'geoarrow.point'})).toThrow(
      'prepareGeoArrowGeometryPort geometryColumn must have one native point, line or polygon encoding'
    );
  });

  it('refuses incompatible dimensions, edges, nested nulls and nonfinite live ordinates', () => {
    const point = arrow.vectorFromArray([[1, 2]], POINT_TYPE);
    expect(() =>
      prepareGeoArrowGeometryPort(geometryTable('geoarrow.point', [point], '{'))
    ).toThrow(
      'prepareGeoArrowGeometryPort geometryColumn extension metadata must be a JSON object'
    );
    expect(() =>
      prepareGeoArrowGeometryPort(geometryTable('geoarrow.point', [point], '{"edges":"spherical"}'))
    ).toThrow('prepareGeoArrowGeometryPort geometryColumn edges must be planar or undeclared');
    const xyz = new arrow.FixedSizeList(3, new arrow.Field('xyz', new arrow.Float64(), false));
    expect(() =>
      prepareGeoArrowGeometryPort(
        geometryTable('geoarrow.point', [arrow.vectorFromArray([[1, 2, 3]], xyz)])
      )
    ).toThrow('prepareGeoArrowGeometryPort geometryColumn must have native XY');
    const nullableLine = new arrow.List(new arrow.Field('linestrings', LINE_TYPE, true));
    expect(() =>
      prepareGeoArrowGeometryPort(
        geometryTable('geoarrow.multilinestring', [arrow.vectorFromArray([[null]], nullableLine)])
      )
    ).toThrow('prepareGeoArrowGeometryPort geometryColumn nested parts and rings must be nonnull');
    for (const coordinates of [
      [1e40, 0],
      [0, NaN]
    ]) {
      const pointWithInvalidOrdinate = arrow.vectorFromArray([coordinates], POINT_TYPE);
      expect(() =>
        prepareGeoArrowGeometryPort(geometryTable('geoarrow.point', [pointWithInvalidOrdinate]))
      ).toThrow('prepareGeoArrowGeometryPort geometryColumn positions must be finite');
    }
  });
});

describe('live GeoArrow geometry materialization', () => {
  it('preserves single geometries, empties, and nulls for grouped GeoParquet-style ports', async () => {
    const validity = Uint32Array.of(1, 1, 0);
    const point: GeoArrowHostGeometryPort = {
      kind: 'points',
      positions: Float32Array.of(3, 4),
      featureOffsets: Uint32Array.of(0, 1, 1, 1)
    };
    const line: GeoArrowHostGeometryPort = {
      kind: 'lines',
      positions: Float32Array.of(3, 4, 5, 6),
      featureOffsets: Uint32Array.of(0, 1, 1, 1),
      lineOffsets: Uint32Array.of(0, 2)
    };
    for (const [geometry, encoding, geometryType, rows] of [
      [point, 'geoarrow.point', 'Point', [[3, 4], [NaN, NaN], null]],
      [
        line,
        'geoarrow.linestring',
        'LineString',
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
      const result = materializeGeoArrowGeometryPort({geometry, encoding, validity});
      expect(readReferenceRows(result.table)).toEqual(rows);
      const bytes = await exportGeoArrowResult(result.table, {...provenance, format: 'geoparquet'});
      const written = arrow.tableFromIPC(readParquet(new Uint8Array(bytes)).intoIPCStream());
      expect(
        readGeoParquetGeometryMetadata(written.schema.metadata.get('geo')!).geometryTypes
      ).toEqual([geometryType]);
      const output = preparePublicGeoArrowGeometryPort(written, {encoding});
      expect(readReferenceRows(materializeGeoArrowGeometryPort(output).table)).toEqual(rows);
    }
    expect(() =>
      materializeGeoArrowGeometryPort(
        {
          geometry: {
            kind: 'points',
            positions: Float32Array.of(1, 2, 3, 4),
            featureOffsets: Uint32Array.of(0, 2)
          }
        },
        {encoding: 'geoarrow.point'}
      )
    ).toThrow('geoarrow.point requires at most one point part per feature');
  });

  it('retains an equivalent inline footer CRS through rematerialization and GeoParquet export', async () => {
    const crs = {
      type: 'GeographicCRS',
      name: 'WGS 84',
      datum: {
        type: 'GeodeticReferenceFrame',
        name: 'World Geodetic System 1984',
        ellipsoid: {name: 'WGS 84', semi_major_axis: 6378137, inverse_flattening: 298.257223563}
      },
      coordinate_system: {
        subtype: 'ellipsoidal',
        axis: [
          {name: 'Geodetic latitude', abbreviation: 'Lat', direction: 'north', unit: 'degree'},
          {name: 'Geodetic longitude', abbreviation: 'Lon', direction: 'east', unit: 'degree'}
        ]
      },
      id: {authority: 'EPSG', code: 4326}
    };
    const metadata = new Map([
      [
        'geo',
        JSON.stringify({
          version: '1.1.0',
          primary_column: 'shape',
          columns: {shape: {encoding: 'point', geometry_types: ['Point'], crs}}
        })
      ]
    ]);
    const points = [arrow.vectorFromArray([[3, 4]], POINT_TYPE)];
    const input = geometryTable('geoarrow.point', points, '{"crs":"EPSG:4326"}', metadata);
    const output = materializeGeoArrowGeometryPort(preparePublicGeoArrowGeometryPort(input));
    expect(
      JSON.parse(output.table.schema.fields[0].metadata.get('ARROW:extension:metadata')!)
    ).toEqual({crs, crs_type: 'projjson'});
    const bytes = await exportGeoArrowResult(output.table, {...provenance, format: 'geoparquet'});
    const written = arrow.tableFromIPC(readParquet(new Uint8Array(bytes)).intoIPCStream());
    expect(readGeoParquetGeometryMetadata(written.schema.metadata.get('geo')!).crs).toEqual(crs);

    const opaque = geometryTable(
      'geoarrow.point',
      points,
      '{"crs":"unknown-local-grid"}',
      metadata
    );
    expect(preparePublicGeoArrowGeometryPort(opaque).frame.metadata?.['crs']).toBe(
      'unknown-local-grid'
    );
  });

  it('retains producer loss evidence and omits a certificate for status-free Arrow inputs', async () => {
    const statusKey = 'luma-contributors:geometry-status';
    const evidence = {count: 1, requiredCount: 3, overflow: 1, complete: 0, vertexCount: 3};
    // The producer counted three implicit ring vertices. Its Arrow row already has explicit closure.
    const shape = arrow.vectorFromArray(
      [
        [
          [
            [0, 0],
            [3, 0],
            [0, 2],
            [0, 0]
          ]
        ]
      ],
      POLYGON_TYPE
    );
    for (const sourceStatus of [evidence, undefined]) {
      const metadata = sourceStatus
        ? new Map([[statusKey, JSON.stringify(sourceStatus)]])
        : undefined;
      const input = geometryTable('geoarrow.polygon', [shape], '{}', metadata);
      const output = materializeGeoArrowGeometryPort(preparePublicGeoArrowGeometryPort(input));
      expect(output.status).toEqual(sourceStatus ?? {count: 1});
      const bytes = await exportGeoArrowResult(output.table, {...provenance, format: 'arrow'});
      const written = arrow.tableFromIPC(new Uint8Array(bytes));
      const serialized = written.schema.metadata.get(statusKey);
      expect(serialized === undefined ? undefined : JSON.parse(serialized)).toEqual(sourceStatus);
    }
  });
  const ringOutput = (): GeoArrowGeometryReadback => ({
    geometry: {
      kind: 'polygons',
      // One implicitly closed triangle and garbage capacity in every column.
      positions: Float32Array.of(0, 0, 2, 0, 0, 3, NaN, NaN),
      featureOffsets: Uint32Array.of(0, 1, 0xffffffff),
      polygonOffsets: Uint32Array.of(0, 1, 0xffffffff),
      ringOffsets: Uint32Array.of(0, 3, 0xffffffff)
    },
    status: {count: 1, requiredCount: 2, overflow: 1, complete: 0, ringCount: 1, vertexCount: 3},
    sourceFeatureRows: Uint32Array.of(23, 0xffffffff),
    sourceFeatureIds: Uint32Array.of(90, 0xffffffff)
  });

  it('closes an implicit ring and materializes only the live prefix with loss evidence', () => {
    const output = materializeGeoArrowGeometryPort(ringOutput(), {encoding: 'geoarrow.polygon'});
    expect(readReferenceRows(output.table)).toEqual([
      [
        [
          [0, 0],
          [2, 0],
          [0, 3],
          [0, 0]
        ]
      ]
    ]);
    expect(Array.from(output.table.getChild('sourceFeatureRows')!)).toEqual([23]);
    expect(Array.from(output.table.getChild('sourceFeatureIds')!)).toEqual([90]);
    expect(output.status).toEqual(ringOutput().status);
    expect(
      JSON.parse(output.table.schema.metadata.get('luma-contributors:geometry-status')!)
    ).toEqual(output.status);
  });

  it('withholds hidden coordinates of null rows even when their Arrow offsets span a part', () => {
    const output = materializeGeoArrowGeometryPort({
      geometry: {
        kind: 'lines',
        positions: Float32Array.of(NaN, 99, 0, 0, 2, 1),
        lineOffsets: Uint32Array.of(0, 1, 3)
      },
      validity: Uint32Array.of(0, 1)
    });
    expect(readReferenceRows(output.table)).toEqual([
      null,
      [
        [0, 0],
        [2, 1]
      ]
    ]);
  });

  it('exports a clipped-away shell as empty and drops a clipped hole from a surviving shell', () => {
    const shell = [
      [0, 0],
      [3, 0],
      [0, 2],
      [0, 0]
    ];
    const input: GeoArrowGeometryReadback = {
      geometry: {
        kind: 'polygons',
        positions: Float32Array.of(0, 0, 3, 0, 0, 2),
        featureOffsets: Uint32Array.of(0, 1, 2),
        polygonOffsets: Uint32Array.of(0, 1, 3),
        ringOffsets: Uint32Array.of(0, 0, 3, 3)
      },
      status: {count: 2, ringCount: 3, vertexCount: 3, overflow: 0},
      validity: Uint32Array.of(1, 1),
      sourceFeatureRows: Uint32Array.of(90, 91)
    };
    const polygons = materializeGeoArrowGeometryPort(input, {encoding: 'geoarrow.polygon'});
    expect(readReferenceRows(polygons.table)).toEqual([[], [shell]]);
    expect(polygons.table.getChild('geometry')!.isValid(0)).toBe(true);
    expect(Array.from(polygons.table.getChild('sourceFeatureRows')!)).toEqual([90, 91]);
    expect(polygons.status).toEqual(input.status);
    const multipolygons = materializeGeoArrowGeometryPort(input);
    expect(readReferenceRows(multipolygons.table)).toEqual([[], [[shell]]]);

    const fullyClipped = materializeGeoArrowGeometryPort({
      geometry: {
        kind: 'polygons',
        positions: new Float32Array(0),
        featureOffsets: Uint32Array.of(0, 1),
        polygonOffsets: Uint32Array.of(0, 1),
        ringOffsets: Uint32Array.of(0, 0)
      },
      status: {count: 1, ringCount: 1, vertexCount: 0},
      validity: Uint32Array.of(1),
      sourceFeatureRows: Uint32Array.of(80)
    });
    expect(readReferenceRows(fullyClipped.table)).toEqual([[]]);
    expect(Array.from(fullyClipped.table.getChild('sourceFeatureRows')!)).toEqual([80]);
    expect(fullyClipped.status).toEqual({count: 1, ringCount: 1, vertexCount: 0});
  });

  it('captures inherited host status words exactly once', () => {
    let countReads = 0;
    let overflowReads = 0;
    const status = new (class {
      get count() {
        countReads++;
        return 1;
      }
      get overflow() {
        overflowReads++;
        return 1;
      }
    })();
    const result = materializeGeoArrowGeometryPort({
      geometry: {kind: 'points', positions: Float32Array.of(1, 2, 3, 4)},
      status
    });
    expect(readReferenceRows(result.table)).toEqual([[1, 2]]);
    expect(result.status).toEqual({count: 1, overflow: 1});
    expect([countReads, overflowReads]).toEqual([1, 1]);
  });

  it('keeps geometry schemas compatible across slices with different null counts', () => {
    const input = arrow.vectorFromArray([[2, 3], null], POINT_TYPE);
    const tables = [input.slice(0, 1), input.slice(1, 2)].map(
      slice =>
        materializeGeoArrowGeometryPort(
          prepareGeoArrowGeometryPort(geometryTable('geoarrow.point', [slice]))
        ).table
    );
    expect(tables.map(table => table.schema.fields[0].nullable)).toEqual([true, true]);
    const combined = new arrow.Table(
      tables[0].schema,
      tables.flatMap(table => table.batches)
    );
    expect(readReferenceRows(combined)).toEqual([[2, 3], null]);
  });

  it('checks the live hierarchy, provenance widths and float64 restoration', () => {
    const input = ringOutput();
    expect(() => materializeGeoArrowGeometryPort({...input, status: {count: 3}})).toThrow(
      'materializeGeoArrowGeometryPort status.count must be an integer in [0, 2]'
    );
    expect(() =>
      materializeGeoArrowGeometryPort({...input, status: {...input.status, ringCount: 2}})
    ).toThrow('materializeGeoArrowGeometryPort status.ringCount must equal');
    expect(() =>
      materializeGeoArrowGeometryPort({...input, status: {...input.status, vertexCount: 2}})
    ).toThrow('materializeGeoArrowGeometryPort status.vertexCount must equal');
    expect(() =>
      materializeGeoArrowGeometryPort({...input, sourceFeatureRows: new Uint32Array()})
    ).toThrow('materializeGeoArrowGeometryPort sourceFeatureRows length must cover status.count');
    expect(() =>
      materializeGeoArrowGeometryPort(input, {geometryColumn: 'sourceFeatureRows'})
    ).toThrow('materializeGeoArrowGeometryPort geometryColumn must be nonempty and distinct');
    expect(() =>
      materializeGeoArrowGeometryPort(input, {frame: {localOrigin: [2 ** 100, 2 ** 100]}})
    ).toThrow('materializeGeoArrowGeometryPort localOrigin must preserve distinct edge endpoints');
    if (input.geometry.kind !== 'polygons') throw new Error('Expected polygon geometry port');
    input.geometry.featureOffsets[0] = 1;
    expect(() => materializeGeoArrowGeometryPort(input)).toThrow(
      'materializeGeoArrowGeometryPort featureOffsets must start at zero'
    );
    input.geometry.featureOffsets[0] = 0;
    input.geometry.ringOffsets[1] = 5;
    expect(() => materializeGeoArrowGeometryPort(input)).toThrow(
      'materializeGeoArrowGeometryPort ringOffsets terminal must be an integer in [0, 4]'
    );
  });

  it('checks graph readback status shape and physical buffer resolution', async () => {
    const device = createNullWebGPUDevice();
    try {
      const graph = new GPUCommandGraph(device);
      const handle = graph.importBuffer({id: 'rows', byteLength: 16, usage: Buffer.STORAGE});
      const positions = graph.createDataView(handle, {format: 'float32x2', length: 2});
      const count = graph.createDataView(handle, {format: 'uint32', length: 2});
      const result = {geometry: {kind: 'points' as const, positions}};
      const resolveBuffer = () => undefined;
      await expect(
        materializeGPUGeoArrowGeometryPort({...result, status: {count}}, {resolveBuffer})
      ).rejects.toThrow('materializeGPUGeoArrowGeometryPort count must contain one uint32 row');
      await expect(materializeGPUGeoArrowGeometryPort(result, {resolveBuffer})).rejects.toThrow(
        'materializeGPUGeoArrowGeometryPort positions must resolve to a caller-owned readback buffer'
      );
      expect(() =>
        uploadGeoArrowGeometryPort(
          graph,
          prepareGeoArrowGeometryPort(slicedMultipolygonFixture()),
          ''
        )
      ).toThrow('uploadGeoArrowGeometryPort id must be a nonempty graph resource prefix');
    } finally {
      device.destroy();
    }
  });

  it('refuses a mutated prepared hierarchy and unaligned feature columns before import', () => {
    const device = createNullWebGPUDevice();
    try {
      const graph = new GPUCommandGraph(device);
      const column = arrow.vectorFromArray(
        [
          [
            [1, 2],
            [3, 4]
          ]
        ],
        LINE_TYPE
      );
      const input = prepareGeoArrowGeometryPort(geometryTable('geoarrow.linestring', [column]));
      if (input.geometry.kind !== 'lines') throw new Error('Expected line geometry port');
      input.geometry.lineOffsets[1] = 3;
      expect(() => uploadGeoArrowGeometryPort(graph, input, 'roads')).toThrow(
        'uploadGeoArrowGeometryPort lineOffsets terminal must be an integer in [0, 2]'
      );
      input.geometry.lineOffsets[1] = 1;
      expect(() => uploadGeoArrowGeometryPort(graph, input, 'roads')).toThrow(
        'uploadGeoArrowGeometryPort lineOffsets terminal must equal its packed child count'
      );
      input.geometry.lineOffsets[1] = 2;
      expect(() =>
        uploadGeoArrowGeometryPort(graph, {...input, encoding: 'geoarrow.point'}, 'roads')
      ).toThrow('uploadGeoArrowGeometryPort encoding must match');
      expect(() =>
        uploadGeoArrowGeometryPort(graph, {...input, validity: Uint32Array.of(1, 1)}, 'roads')
      ).toThrow('uploadGeoArrowGeometryPort validity length must equal the feature count');
      // A failed preflight cannot have published even the first default buffer.
      expect(() =>
        graph.importBuffer({id: 'roads-positions', byteLength: 8, usage: Buffer.STORAGE})
      ).not.toThrow();
    } finally {
      device.destroy();
    }
  });
});
