// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import * as arrow from 'apache-arrow';

// Synthetic NAD83 definition with the authority axis order. Geometry itself uses XY (lon/lat).
export const NAD83 = {
  type: 'GeographicCRS',
  name: 'NAD83',
  datum: {
    type: 'GeodeticReferenceFrame',
    name: 'North American Datum 1983',
    ellipsoid: {name: 'GRS 1980', semi_major_axis: 6378137, inverse_flattening: 298.257222101}
  },
  coordinate_system: {
    subtype: 'ellipsoidal',
    axis: [
      {name: 'Geodetic latitude', abbreviation: 'Lat', direction: 'north', unit: 'degree'},
      {name: 'Geodetic longitude', abbreviation: 'Lon', direction: 'east', unit: 'degree'}
    ]
  },
  id: {authority: 'EPSG', code: 4269}
};

export const WGS84 = {
  ...NAD83,
  name: 'WGS 84',
  datum: {
    type: 'GeodeticReferenceFrame',
    name: 'World Geodetic System 1984',
    ellipsoid: {name: 'WGS 84', semi_major_axis: 6378137, inverse_flattening: 298.257223563}
  },
  id: {authority: 'EPSG', code: 4326}
};

export const PROVENANCE = {
  sourceDatasetIds: ['synthetic:tracé', 'synthetic:survey/rev-2'],
  computationRecord: {id: 'synthetic-polygon', runId: 'run-02', executionId: 'execution-13'}
};
export const GEOMETRY_METADATA = JSON.stringify({
  crs: NAD83,
  crs_type: 'projjson',
  producer: 'test'
});
export const GEOMETRY_STATUS = JSON.stringify({
  count: 4,
  complete: 0,
  overflow: 1,
  requiredCount: 5
});

// Outer square area 36, clockwise hole area 4, independent triangle area 2.
const SHELL = [
  [-75, 40],
  [-69, 40],
  [-69, 46],
  [-75, 46],
  [-75, 40]
];
const HOLE = [
  [-74, 41],
  [-74, 43],
  [-72, 43],
  [-72, 41],
  [-74, 41]
];
const TRIANGLE = [
  [-66, 41],
  [-64, 41],
  [-66, 43],
  [-66, 41]
];
export const POLYGON_ROWS = [[SHELL, HOLE], null, [], [TRIANGLE]];
export const SOURCE_IDS = [4294967294, 8, 19, 7];
export const FEATURE_IDS = [9007199254740993n, -9007199254740995n, 170n, 1n];
export const LABELS = ['holed', null, 'empty', 'triangle'];

export function withInheritedCRS(
  table: arrow.Table,
  edges: 'planar' | 'spherical',
  crs = NAD83
): arrow.Table {
  table.schema.metadata.set(
    'geo',
    JSON.stringify({
      version: '1.1.0',
      primary_column: 'outline',
      columns: {
        outline: {encoding: 'polygon', geometry_types: ['Polygon'], crs, edges}
      }
    })
  );
  return table;
}

/** Uses physical Arrow buffers for logical values the published Parquet writer can change. */
export function makeNativeParquetAttributes(): arrow.Table {
  const nullBitmap = Uint8Array.of(0b00000111);
  const mapEntries = new arrow.Struct<{key: arrow.Bool; value: arrow.Uint32}>([
    new arrow.Field('key', new arrow.Bool(), false),
    new arrow.Field('value', new arrow.Uint32(), false)
  ]);
  const table = new arrow.Table({
    lineage: arrow.vectorFromArray(
      [[99], [17, 29], [], null],
      new arrow.List(new arrow.Field('item', new arrow.Uint32()))
    ),
    observed: arrow.makeVector(
      arrow.makeData({
        type: new arrow.TimestampMicrosecond(),
        data: BigInt64Array.of(7n, 1_000_000n, 9_007_199_254_740_993n, 0n),
        length: 4,
        nullCount: 1,
        nullBitmap
      })
    ),
    day: arrow.makeVector(
      arrow.makeData({
        type: new arrow.DateDay(),
        data: Int32Array.of(4, 1, -1, 0),
        length: 4,
        nullCount: 1,
        nullBitmap
      })
    ),
    amount: arrow.makeVector(
      arrow.makeData({
        type: new arrow.Decimal(2, 9),
        data: Uint32Array.of(
          0,
          0,
          0,
          0,
          1234,
          0,
          0,
          0,
          0xfffffb2e,
          0xffffffff,
          0xffffffff,
          0xffffffff,
          0,
          0,
          0,
          0
        ),
        length: 4,
        nullCount: 1,
        nullBitmap
      })
    ),
    flags: arrow.makeVector(
      arrow.makeData({
        type: new arrow.Map_(new arrow.Field('entries', mapEntries, false)),
        valueOffsets: Int32Array.of(0, 1, 2, 2, 2),
        nullCount: 1,
        nullBitmap,
        child: arrow.makeData({
          type: mapEntries,
          length: 2,
          children: [
            arrow.makeData({type: new arrow.Bool(), data: Uint8Array.of(1), length: 2}),
            arrow.makeData({type: new arrow.Uint32(), data: Uint32Array.of(99, 7)})
          ]
        })
      })
    )
  });
  return table.slice(1, 4);
}

export function makeVectorResultTable(extensionMetadata = GEOMETRY_METADATA): arrow.Table {
  const coordType = new arrow.FixedSizeList(2, new arrow.Field('xy', new arrow.Float64(), false));
  const ringType = new arrow.List(new arrow.Field('vertices', coordType, false));
  const polygonType = new arrow.List(new arrow.Field('rings', ringType, false));
  const rawTable = new arrow.Table({
    outline: arrow.vectorFromArray([[TRIANGLE], ...POLYGON_ROWS, [SHELL]], polygonType),
    sourceIds: arrow.vectorFromArray([17, ...SOURCE_IDS, 5], new arrow.Uint32()),
    featureId: arrow.vectorFromArray([2n, ...FEATURE_IDS, 3n], new arrow.Int64()),
    label: arrow.vectorFromArray(['padding', ...LABELS, 'trailing padding'], new arrow.Utf8())
  });
  const fields = rawTable.schema.fields.slice();
  fields[0] = fields[0].clone({
    metadata: new Map([
      ['ARROW:extension:name', 'geoarrow.polygon'],
      ['ARROW:extension:metadata', extensionMetadata],
      ['application:geometry-role', 'result outline']
    ])
  });
  const schema = new arrow.Schema(
    fields,
    new Map([
      ['luma-contributors:geometry-status', GEOMETRY_STATUS],
      ['application:result', 'synthetic']
    ])
  );
  // Use distinct batches starting at an odd bitmap offset and retain different sentinels on either side.
  return new arrow.Table(
    schema,
    [rawTable.slice(1, 3), rawTable.slice(3, 5)].map(
      slice => new arrow.RecordBatch(schema, slice.batches[0].data)
    )
  );
}

export function readNativePolygons(table: arrow.Table, name = 'outline'): (number[][][] | null)[] {
  const geometry = table.getChild(name) as arrow.Vector<
    arrow.List<arrow.List<arrow.FixedSizeList<arrow.Float64>>>
  >;
  return Array.from(geometry, polygon =>
    polygon === null
      ? null
      : Array.from(polygon, ring => {
          if (!ring) throw new Error('Expected a non-null ring');
          return Array.from(ring, position => {
            if (!position) throw new Error('Expected a non-null position');
            return Array.from(position, coordinate => {
              if (coordinate === null) throw new Error('Expected a non-null coordinate');
              return coordinate;
            });
          });
        })
  );
}

/** Test-only reference for the little- or big-endian XY Polygon subset of ISO WKB. */
export function readWKBPolygons(table: arrow.Table, name = 'outline'): (number[][][] | null)[] {
  const geometry = table.getChild(name) as arrow.Vector<arrow.Binary>;
  return Array.from(geometry, bytes => {
    if (bytes === null) return null;
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const byteOrder = view.getUint8(0);
    const littleEndian = byteOrder === 1;
    if (byteOrder > 1 || view.getUint32(1, littleEndian) !== 3)
      throw new Error('Expected WKB XY Polygon');
    let offset = 5;
    const readCount = () => {
      const value = view.getUint32(offset, littleEndian);
      offset += 4;
      return value;
    };
    const rings = Array.from({length: readCount()}, () =>
      Array.from({length: readCount()}, () => {
        const coordinate = [
          view.getFloat64(offset, littleEndian),
          view.getFloat64(offset + 8, littleEndian)
        ];
        offset += 16;
        return coordinate;
      })
    );
    if (offset !== bytes.byteLength) throw new Error('WKB Polygon has trailing bytes');
    return rings;
  });
}
