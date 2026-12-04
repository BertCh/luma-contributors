// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import * as arrow from 'apache-arrow';

export const ORIGIN = [2 ** 35, -(2 ** 36)] as const;
export const METADATA = {crs: 'EPSG:3857', crs_type: 'authority_code', epoch: 2020};
export const FEATURE_OFFSETS = [0, 2, 2, 2, 3];
export const POLYGON_OFFSETS = [0, 2, 3, 4];
export const RING_OFFSETS = [0, 5, 10, 14, 18];
export const VALIDITY = [1, 1, 0, 1];
export const SOURCE_ROWS = [42, 43, 44, 45];

type Position = [number, number];
type Ring = Position[];
type Polygon = Ring[];
type Multipolygon = Polygon[];

const shell: Ring = [
  [0, 0],
  [8, 0],
  [8, 8],
  [0, 8],
  [0, 0]
];
const hole: Ring = [
  [2, 2],
  [2, 6],
  [6, 6],
  [6, 2],
  [2, 2]
];
const island: Ring = [
  [12, 0],
  [14, 0],
  [12, 2],
  [12, 0]
];
const separateShell: Ring = [
  [-6, 0],
  [-4, 0],
  [-6, 2],
  [-6, 0]
];

function absolute(geometry: Multipolygon): Multipolygon {
  return geometry.map(polygon =>
    polygon.map(ring => ring.map(([x, y]) => [ORIGIN[0] + x, ORIGIN[1] + y]))
  );
}

export const POLYGON_ROWS = [
  absolute([[shell, hole], [island]]),
  [],
  null,
  absolute([[separateShell]])
];

export const RELATIVE_POSITIONS = [...shell, ...hole, ...island, ...separateShell].flat();

export function geometryTable(
  encoding: string,
  chunks: readonly arrow.Vector[],
  extensionMetadata = JSON.stringify(METADATA),
  schemaMetadata?: Map<string, string>
): arrow.Table {
  const schema = new arrow.Schema(
    [
      new arrow.Field(
        'shape',
        chunks[0].type,
        true,
        new Map([
          ['ARROW:extension:name', encoding],
          ['ARROW:extension:metadata', extensionMetadata]
        ])
      )
    ],
    schemaMetadata
  );
  return new arrow.Table(
    schema,
    chunks.map(
      chunk =>
        new arrow.RecordBatch(
          schema,
          arrow.makeData({
            type: new arrow.Struct(schema.fields),
            length: chunk.length,
            children: [chunk.data[0]]
          })
        )
    )
  );
}

function list(name: string, type: arrow.DataType): arrow.List {
  return new arrow.List(new arrow.Field(name, type, false));
}

export const POINT_TYPE = new arrow.FixedSizeList(
  2,
  new arrow.Field('xy', new arrow.Float64(), false)
);
export const LINE_TYPE = list('vertices', POINT_TYPE);
export const MULTILINE_TYPE = list('linestrings', LINE_TYPE);
export const POLYGON_TYPE = list('rings', LINE_TYPE);
export const MULTIPOLYGON_TYPE = list('polygons', POLYGON_TYPE);

export function slicedMultipolygonFixture(): arrow.Table {
  const other = absolute([
    [
      [
        [40, 0],
        [41, 0],
        [40, 1],
        [40, 0]
      ]
    ]
  ]);
  const [first, empty, missing, last] = POLYGON_ROWS;
  const firstBatch = arrow.vectorFromArray([other, first, empty, other], MULTIPOLYGON_TYPE);
  const secondBatch = arrow.vectorFromArray([other, missing, last, other], MULTIPOLYGON_TYPE);
  return geometryTable('geoarrow.multipolygon', [firstBatch.slice(1, 3), secondBatch.slice(1, 3)]);
}

/** Decodes logical Arrow cells independently of the resident offsets and the loaders.gl builder. */
export function readReferenceRows(table: arrow.Table, name = 'geometry'): unknown[] {
  const column = table.getChild(name);
  if (!column) throw new Error('Expected Arrow geometry column ' + name);
  function asNestedArrays(value: unknown): unknown {
    return value instanceof arrow.Vector ? Array.from(value, asNestedArrays) : value;
  }
  return Array.from({length: table.numRows}, (_, row) => asNestedArrays(column.get(row)));
}
