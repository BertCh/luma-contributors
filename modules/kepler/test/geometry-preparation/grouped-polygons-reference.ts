// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import * as arrow from 'apache-arrow';

type Position = [number, number, number];

export const FEATURE_IDS = ['9007199254740993', '9007199254740992'];
export const VERTEX_COLUMNS = {
  featureId: 'parcel',
  partOrder: 'component',
  ringOrder: 'boundary',
  vertexOrder: 'sequence',
  longitude: 'longitude',
  latitude: 'latitude',
  altitude: 'altitude'
};

/** Exact dyadic XY and a sloping altitude plane for independently chosen pick locations. */
export function position(horizontal: number, vertical: number): Position {
  return [horizontal / 4096, vertical / 4096, 60 + 3 * horizontal + 2 * vertical];
}

const SHELL = [position(-12, -6), position(0, -6), position(0, 6), position(-12, 6)];
const HOLE = [position(-8, -2), position(-8, 2), position(-4, 2), position(-4, -2)];
const ISLAND = [position(4, 8), position(8, 8), position(8, 12), position(4, 12)];
const NEIGHBOR: Position[] = [
  [0, -6 / 4096, 60],
  position(12, -6),
  position(12, 6),
  position(0, 6)
];

// By inspection, the first feature has two parts (two rings and one ring), the second has
// one part and one ring. All four rings close after four distinct vertices.
export const FEATURE_PART_OFFSETS = [0, 2, 3];
export const PART_RING_OFFSETS = [0, 2, 3, 4];
export const RING_VERTEX_OFFSETS = [0, 5, 10, 15, 20];
export const CLOSED_XYZ = [SHELL, HOLE, ISLAND, NEIGHBOR].flatMap(ring =>
  [...ring, ring[0]].flat()
);
export const FILL_XYZW = [SHELL, HOLE, ISLAND, NEIGHBOR].flatMap(ring =>
  ring.flatMap(vertex => [...vertex, 0])
);

type Vertex = {
  featureId: bigint;
  partOrder: number;
  ringOrder: number;
  vertexOrder: number;
  position: Position;
};

export function makeVertexTable(
  vertices: readonly Vertex[],
  featureIds: arrow.Vector = arrow.makeVector(
    BigUint64Array.from(vertices, vertex => vertex.featureId)
  )
): arrow.Table {
  return new arrow.Table({
    parcel: featureIds,
    component: arrow.makeVector(Int32Array.from(vertices, vertex => vertex.partOrder)),
    boundary: arrow.makeVector(Int32Array.from(vertices, vertex => vertex.ringOrder)),
    sequence: arrow.makeVector(Int32Array.from(vertices, vertex => vertex.vertexOrder)),
    longitude: arrow.makeVector(Float64Array.from(vertices, vertex => vertex.position[0])),
    latitude: arrow.makeVector(Float64Array.from(vertices, vertex => vertex.position[1])),
    altitude: arrow.makeVector(Float64Array.from(vertices, vertex => vertex.position[2]))
  });
}

export function makeShuffledVertices(): arrow.Table {
  const rings = [SHELL, [...HOLE, HOLE[0]], ISLAND, NEIGHBOR];
  // A hole vertex appears first and an island vertex before the shell. The neighbor first
  // appears at source row nine, in the second batch.
  const inputOrder = [
    [1, 2],
    [2, 3],
    [0, 3],
    [1, 4],
    [0, 0],
    [2, 1],
    [1, 0],
    [2, 0],
    [0, 2],
    [3, 1],
    [1, 3],
    [3, 0],
    [0, 1],
    [2, 2],
    [3, 2],
    [1, 1],
    [3, 3]
  ];
  const vertices = inputOrder.map(([ring, vertex]) => ({
    featureId: BigInt(FEATURE_IDS[ring === 3 ? 1 : 0]),
    partOrder: ring === 2 ? 22 : 5,
    ringOrder: ring === 1 ? 9 : 3,
    vertexOrder: vertex * 2 + 10,
    position: rings[ring][vertex]
  }));
  return makeVertexTable(vertices.slice(0, 8)).concat(makeVertexTable(vertices.slice(8)));
}

export function makeTriangleVertices(): Vertex[] {
  return SHELL.slice(0, 3).map((coordinate, vertexOrder) => ({
    featureId: 17n,
    partOrder: 0,
    ringOrder: 0,
    vertexOrder,
    position: coordinate
  }));
}

/** Native GeoArrow control with manually specified offsets and closed, packed XYZ values. */
export function makeReferencePolygonTable(): arrow.Table {
  const floatType = new arrow.Float64();
  const coordinateType = new arrow.FixedSizeList(3, new arrow.Field('xyz', floatType, false));
  const ringType = new arrow.List(new arrow.Field('vertices', coordinateType, false));
  const partType = new arrow.List(new arrow.Field('rings', ringType, false));
  const geometryType = new arrow.List(new arrow.Field('polygons', partType, false));
  const coordinates = arrow.makeData({
    type: coordinateType,
    length: 20,
    child: arrow.makeData({type: floatType, data: Float64Array.from(CLOSED_XYZ), length: 60})
  });
  const rings = arrow.makeData({
    type: ringType,
    length: 4,
    valueOffsets: Int32Array.from(RING_VERTEX_OFFSETS),
    child: coordinates
  });
  const parts = arrow.makeData({
    type: partType,
    length: 3,
    valueOffsets: Int32Array.from(PART_RING_OFFSETS),
    child: rings
  });
  const polygons = arrow.makeData({
    type: geometryType,
    length: 2,
    valueOffsets: Int32Array.from(FEATURE_PART_OFFSETS),
    child: parts
  });
  const idType = new arrow.Utf8();
  const schema = new arrow.Schema([
    new arrow.Field('featureId', idType, false),
    new arrow.Field(
      'geometry',
      geometryType,
      false,
      new Map([['ARROW:extension:name', 'geoarrow.multipolygon']])
    )
  ]);
  const features = arrow.vectorFromArray(FEATURE_IDS, idType);
  return new arrow.Table(
    new arrow.RecordBatch(
      schema,
      arrow.makeData({
        type: new arrow.Struct(schema.fields),
        length: 2,
        nullCount: 0,
        children: [features.data[0], polygons]
      })
    )
  );
}
