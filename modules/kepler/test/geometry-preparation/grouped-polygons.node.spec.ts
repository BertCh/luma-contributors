// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import * as arrow from 'apache-arrow';
import {convertGeoArrowGeometry} from '@loaders.gl/core/geoarrow';
import {expect, test, vi} from 'vitest';
import * as gpuVectorLayerUtils from '../../../../examples/deck/kepler-compute/gpu-layers/layers/gpu-vector-layer-utils';
import {
  assembleKeplerGroupedPolygons,
  type GroupedPolygonColumns
} from '../../../../examples/deck/kepler-compute/src/geometry-preparation/grouped-polygons/grouped-polygons';
import {
  iterateGroupedPolygonIds,
  readGroupedPolygonId
} from '../../../../examples/deck/kepler-compute/src/geometry-preparation/grouped-polygons/grouped-polygon-identity';
import {preparePublishedGeometry} from '../../../../examples/deck/kepler-compute/src/source-publication';
import {readViewerLayer} from '../../../../examples/deck/kepler-compute/src/standalone-viewer-config';
import {createViewerDataset} from '../../../../examples/deck/kepler-compute/src/standalone-viewer-data';
import {buildViewerLayers} from '../../../../examples/deck/kepler-compute/src/standalone-viewer-layers';
import {
  CLOSED_XYZ,
  FEATURE_IDS,
  FEATURE_PART_OFFSETS,
  PART_RING_OFFSETS,
  RING_VERTEX_OFFSETS,
  VERTEX_COLUMNS,
  makeReferencePolygonTable,
  makeShuffledVertices,
  makeTriangleVertices,
  makeVertexTable
} from './grouped-polygons-reference';

function readLayout(vector: arrow.Vector) {
  const features = vector.data[0];
  const parts = features.children[0];
  const rings = parts.children[0];
  const coordinates = rings.children[0];
  return {
    featureParts: Array.from(features.valueOffsets.subarray(0, features.length + 1)),
    partRings: Array.from(parts.valueOffsets.subarray(0, parts.length + 1)),
    ringVertices: Array.from(rings.valueOffsets.subarray(0, rings.length + 1)),
    xyz: Array.from(
      coordinates.children[0].values.subarray(0, coordinates.length * 3) as Float64Array
    )
  };
}

/** Count physical chunk accesses without relying on elapsed time. */
function trackChunkReads(column: arrow.Vector): () => number {
  let reads = 0;
  Object.defineProperty(column, 'data', {
    value: new Proxy(column.data, {
      get(chunks, property, receiver) {
        if (typeof property === 'string' && /^\d+$/.test(property)) reads++;
        return Reflect.get(chunks, property, receiver);
      }
    })
  });
  return () => reads;
}

test('visits each UTF-8 ID chunk once during many-batch assembly', () => {
  const triangle = makeTriangleVertices();
  const partCount = 64;
  const vertices = Array.from({length: partCount}, (_, partOrder) =>
    triangle.map(vertex => ({...vertex, partOrder}))
  ).flat();
  const ids = vertices.map(vertex => (vertex.partOrder < partCount / 2 ? '\uFEFFA' : 'A'));
  const unchunked = makeVertexTable(vertices).setChild(
    VERTEX_COLUMNS.featureId,
    arrow.vectorFromArray(ids, new arrow.Utf8())
  );
  const [batch] = unchunked.batches;
  const source = new arrow.Table(
    unchunked.schema,
    Array.from({length: partCount}, (_, part) => batch.slice(part * 3, part * 3 + 3))
  );
  const getSourceColumn = source.getChild.bind(source);
  const featureIds = getSourceColumn(VERTEX_COLUMNS.featureId)!;
  expect(featureIds.data).toHaveLength(partCount);
  const reads = trackChunkReads(featureIds);
  const spy = vi
    .spyOn(source, 'getChild')
    .mockImplementation(name =>
      name === VERTEX_COLUMNS.featureId ? featureIds : getSourceColumn(name)
    );
  try {
    const prepared = assembleKeplerGroupedPolygons(source, VERTEX_COLUMNS);
    expect(Array.from(prepared.sourceFeatureRows)).toEqual([0, 96]);
    const outputIds = prepared.table.getChild('featureId')!;
    expect(Array.from(iterateGroupedPolygonIds(outputIds))).toEqual(['\uFEFFA', 'A']);
    expect(reads()).toBe(partCount);
  } finally {
    spy.mockRestore();
  }
});

test('indexes random chunked dictionary IDs once and skips empty chunks', () => {
  const textType = new arrow.Utf8();
  const type = new arrow.Dictionary(textType, new arrow.Int8());
  const chunkCount = 64;
  const chunks = Array.from({length: chunkCount}, (_, index) => {
    // All physical chunks reuse key zero, with a different local label or a null value.
    const dictionary = arrow
      .vectorFromArray(['ignored', index === 30 ? null : `\uFEFF${index}`], textType)
      .slice(1);
    return arrow.makeData({
      type,
      data: Int8Array.of(0),
      length: 1,
      dictionary
    });
  });
  const empty = chunks[0].slice(0, 0);
  const column = new arrow.Vector([
    empty,
    ...chunks.slice(0, 32),
    empty,
    ...chunks.slice(32),
    empty
  ]);
  const reads = trackChunkReads(column);
  expect(readGroupedPolygonId(column, 63)).toBe('\uFEFF63');
  expect(reads()).toBe(column.data.length + 1);
  const indexedReads = reads();
  expect([0, 32, 31, 30, 63, -1, 64].map(row => readGroupedPolygonId(column, row))).toEqual([
    '\uFEFF0',
    '\uFEFF32',
    '\uFEFF31',
    null,
    '\uFEFF63',
    null,
    null
  ]);
  expect(reads() - indexedReads).toBe(5);
  expect(Array.from(iterateGroupedPolygonIds(column))).toEqual(
    Array.from({length: chunkCount}, (_, index) => (index === 30 ? null : `\uFEFF${index}`))
  );
});

test('assembles shuffled Arrow batches in explicit part, ring and vertex order', () => {
  const source = makeShuffledVertices();
  expect(source.batches.map(batch => batch.numRows)).toEqual([8, 9]);
  const {table, sourceFeatureRows} = assembleKeplerGroupedPolygons(source, VERTEX_COLUMNS);
  // The control uses hand-written topology offsets and XYZ, independent of the grouping routine.
  const layout = {
    featureParts: FEATURE_PART_OFFSETS,
    partRings: PART_RING_OFFSETS,
    ringVertices: RING_VERTEX_OFFSETS,
    xyz: CLOSED_XYZ
  };
  const actual = readLayout(table.getChild('geometry')!);
  expect(actual).toEqual(layout);
  const reference = makeReferencePolygonTable();
  expect(readLayout(reference.getChild('geometry')!)).toEqual(layout);
  expect(Array.from(sourceFeatureRows)).toEqual([0, 9]);
  expect(actual.xyz.slice(3, 6)).toEqual([0, -6 / 4096, 48]);
  expect(actual.xyz.slice(45, 48)).toEqual([0, -6 / 4096, 60]);
  expect(Array.from(table.getChild('featureId')!)).toEqual(FEATURE_IDS);
  expect(Number(FEATURE_IDS[0])).toBe(Number(FEATURE_IDS[1]));

  const prepared = preparePublishedGeometry(table, 'geometry');
  const control = preparePublishedGeometry(reference, 'geometry');
  expect(prepared.metadata).toEqual(control.metadata);
  expect(prepared.metadata.hasZ).toBe(true);
  expect(prepared.batches[0].polygonOutlines).toEqual(control.batches[0].polygonOutlines);
  expect(Array.from(prepared.batches[0].polygonOutlines.sourceRows)).toEqual([0, 0, 0, 1]);
  expect(Array.from(prepared.batches[0].polygonOutlines.sideOrientations!)).toEqual([1, 1, 1, 1]);
});

test('supports dictionary IDs, one part, default altitude and a typed empty table', () => {
  const source = makeVertexTable(makeTriangleVertices()).setChild(
    'parcel',
    arrow.vectorFromArray(['parcel-7', 'parcel-7', 'parcel-7'])
  );
  const columns = {...VERTEX_COLUMNS, partOrder: undefined, altitude: undefined};
  const {table} = assembleKeplerGroupedPolygons(source, columns);
  expect(Array.from(table.getChild('featureId')!)).toEqual(['parcel-7']);
  const layout = readLayout(table.getChild('geometry')!);
  expect(layout.featureParts).toEqual([0, 1]);
  expect(layout.partRings).toEqual([0, 1]);
  expect(layout.ringVertices).toEqual([0, 4]);
  expect(layout.xyz.filter((_, index) => index % 3 === 2)).toEqual([0, 0, 0, 0]);
  const empty = assembleKeplerGroupedPolygons(source.slice(0, 0), columns);
  expect(empty.table.numRows).toBe(0);
  expect(empty.sourceFeatureRows).toHaveLength(0);
});

test('closes rings in XYZ, preserving a final vertex that shares only the starting XY', () => {
  const vertices = makeTriangleVertices();
  const [longitude, latitude, altitude] = vertices[0].position;
  vertices.push({...vertices[0], vertexOrder: 3, position: [longitude, latitude, altitude + 10]});
  const {table} = assembleKeplerGroupedPolygons(makeVertexTable(vertices), VERTEX_COLUMNS);
  const {xyz, ringVertices} = readLayout(table.getChild('geometry')!);
  expect(ringVertices).toEqual([0, 5]);
  expect(xyz.slice(-6)).toEqual([
    longitude,
    latitude,
    altitude + 10,
    longitude,
    latitude,
    altitude
  ]);
});

test.each(
  Object.keys(VERTEX_COLUMNS) as (keyof GroupedPolygonColumns)[]
)('refuses a missing %s column before ingesting vertices', role => {
  const source = makeVertexTable(makeTriangleVertices());
  expect(() =>
    assembleKeplerGroupedPolygons(source, {...VERTEX_COLUMNS, [role]: 'missing'})
  ).toThrow(`grouped-polygons ${role} must name one Arrow source column`);
});

test.each([
  ['partOrder', 'component'],
  ['ringOrder', 'boundary'],
  ['vertexOrder', 'sequence'],
  ['longitude', 'longitude'],
  ['latitude', 'latitude'],
  ['altitude', 'altitude']
] as const)('rejects a temporal %s field even when no rows are present', (role, name) => {
  const timestamp = arrow.makeVector(
    arrow.makeData({
      type: new arrow.TimestampMillisecond(),
      data: new BigInt64Array([0n, 1n, 2n]),
      length: 3
    })
  );
  const source = makeVertexTable(makeTriangleVertices()).setChild(name, timestamp);
  for (const input of [source, source.slice(0, 0)]) {
    expect(() => assembleKeplerGroupedPolygons(input, VERTEX_COLUMNS)).toThrow(
      `grouped-polygons ${role} must use an integer or floating-point Arrow column`
    );
  }
});

test.each([
  'plain',
  'dictionary'
] as const)('keeps leading U+FEFF in %s Arrow IDs through IPC', storage => {
  const first = makeTriangleVertices();
  const vertices = [
    ...first,
    ...first.map(vertex => ({
      ...vertex,
      partOrder: 2,
      position: [
        vertex.position[0] + 1,
        vertex.position[1],
        vertex.position[2]
      ] as typeof vertex.position
    }))
  ];
  const ids = ['A', 'A', 'A', '\uFEFFA', '\uFEFFA', '\uFEFFA'];
  const featureIds =
    storage === 'dictionary'
      ? arrow.vectorFromArray(ids, new arrow.Dictionary(new arrow.Utf8(), new arrow.Int8()))
      : arrow.vectorFromArray(ids, new arrow.Utf8());
  // Construct the field with its final type so the IPC schema and record batch agree.
  const retained = arrow.tableFromIPC(arrow.tableToIPC(makeVertexTable(vertices, featureIds)));
  const {table, sourceFeatureRows} = assembleKeplerGroupedPolygons(retained, VERTEX_COLUMNS);
  expect(table.numRows).toBe(2);
  expect(Array.from(sourceFeatureRows)).toEqual([0, 3]);
  const viewer = createViewerDataset('exact', arrow.tableFromIPC(arrow.tableToIPC(table)));
  expect(viewer.readStrings('featureId')).toEqual(['A', '\uFEFFA']);
  expect(viewer.readGroupedPolygon('geometry', 1)?.feature.id).toBe('\uFEFFA');
});

test('refuses invalid ID storage and invalid ID values', () => {
  const source = makeVertexTable(makeTriangleVertices());
  const replaceIds = (vector: arrow.Vector) => source.setChild('parcel', vector);
  expect(() =>
    assembleKeplerGroupedPolygons(
      replaceIds(arrow.vectorFromArray([true, true, true])),
      VERTEX_COLUMNS
    )
  ).toThrow('grouped-polygons featureId must use a text or numeric Arrow column');
  for (const identifiers of [
    arrow.vectorFromArray([null, 'parcel', 'parcel'], new arrow.Utf8()),
    arrow.vectorFromArray(['', 'parcel', 'parcel'], new arrow.Utf8()),
    arrow.vectorFromArray([9007199254740992, 1, 1], new arrow.Float64())
  ]) {
    expect(() => assembleKeplerGroupedPolygons(replaceIds(identifiers), VERTEX_COLUMNS)).toThrow(
      'grouped-polygons featureId at row 0 must be nonempty text or an exact integer ID'
    );
  }
});

test.each([
  ['partOrder', 'component', -1],
  ['ringOrder', 'boundary', 1.5],
  ['vertexOrder', 'sequence', null]
] as const)('refuses invalid %s', (role, column, value) => {
  const source = makeVertexTable(makeTriangleVertices()).setChild(
    column,
    arrow.vectorFromArray([value, 1, 2], new arrow.Float64())
  );
  expect(() => assembleKeplerGroupedPolygons(source, VERTEX_COLUMNS)).toThrow(
    `grouped-polygons ${role} at row 0 must be a nonnegative safe integer`
  );
});

test.each([
  ['longitude', Infinity],
  ['latitude', 1e40],
  ['altitude', null]
] as const)('refuses invalid %s', (role, value) => {
  const source = makeVertexTable(makeTriangleVertices()).setChild(
    role,
    arrow.vectorFromArray([value, 1, 2], new arrow.Float64())
  );
  expect(() => assembleKeplerGroupedPolygons(source, VERTEX_COLUMNS)).toThrow(
    `grouped-polygons ${role} at row 0 must be a finite numeric coordinate in Float32 range`
  );
});

test('refuses ambiguous vertex order and rings with fewer than three distinct XY vertices', () => {
  const triangle = makeTriangleVertices();
  expect(() =>
    assembleKeplerGroupedPolygons(
      makeVertexTable([triangle[0], triangle[1], {...triangle[2], vertexOrder: 1}]),
      VERTEX_COLUMNS
    )
  ).toThrow('grouped-polygons vertexOrder at row 2 must be unique within its ring');
  const [longitude, latitude] = triangle[0].position;
  expect(() =>
    assembleKeplerGroupedPolygons(
      makeVertexTable([
        triangle[0],
        triangle[1],
        {...triangle[2], position: [longitude, latitude, 500]}
      ]),
      VERTEX_COLUMNS
    )
  ).toThrow(
    'grouped-polygons ringOrder at row 0 must identify a ring with at least three distinct XY vertices'
  );
});

test('refuses source-offset and pickable-feature overflow before publishing', () => {
  const triangle = makeTriangleVertices();
  const source = Object.create(makeVertexTable(triangle), {
    numRows: {value: 536870912}
  }) as arrow.Table;
  expect(() => assembleKeplerGroupedPolygons(source, VERTEX_COLUMNS)).toThrow(
    'grouped-polygons source vertex rows must be at most 536870911'
  );
  const threeFeatures = makeVertexTable(
    [1n, 2n, 3n].flatMap(featureId => triangle.map(vertex => ({...vertex, featureId})))
  );
  const pickingLimit = vi
    .spyOn(gpuVectorLayerUtils, 'GPU_VECTOR_MAXIMUM_PICKABLE_ROWS', 'get')
    .mockReturnValue(2 as number as typeof gpuVectorLayerUtils.GPU_VECTOR_MAXIMUM_PICKABLE_ROWS);
  try {
    expect(() => assembleKeplerGroupedPolygons(threeFeatures, VERTEX_COLUMNS)).toThrow(
      'grouped-polygons feature count must be at most 2'
    );
  } finally {
    pickingLimit.mockRestore();
  }
});

test('standalone viewer keeps grouped IDs and legacy GeoJSON source row identities', () => {
  const {table} = assembleKeplerGroupedPolygons(makeShuffledVertices(), VERTEX_COLUMNS);
  const grouped = createViewerDataset('grouped', arrow.tableFromIPC(arrow.tableToIPC(table)));
  const legacyFeature = {
    type: 'Feature',
    id: 'legacy',
    geometry: {
      type: 'MultiPolygon',
      coordinates: grouped.readGroupedPolygon('geometry', 1)!.feature.geometry.coordinates
    },
    properties: {label: 'original'}
  };
  const legacy = createViewerDataset(
    'legacy',
    arrow.tableFromArrays({geometry: [null, JSON.stringify(legacyFeature)]})
  );
  const specs = [grouped, legacy].map(
    dataset =>
      readViewerLayer({
        id: dataset.datasetId,
        type: 'geojson',
        config: {dataId: dataset.datasetId, columns: {geojson: 'geometry'}}
      })!
  );
  const parseJson = vi.fn((_datasetId: string, _field: string, row: number) =>
    row === 1 ? legacyFeature : null
  );
  const context = {
    datasets: new Map([
      ['grouped', grouped],
      ['legacy', legacy]
    ]),
    currentTime: 0,
    parseJson
  };
  const result = buildViewerLayers(specs, {...context, filters: []});
  expect(result.skipped).toEqual([]);
  expect([...result.pickTargets]).toEqual([
    ['grouped', 'grouped'],
    ['legacy', 'legacy']
  ]);
  const [groupedLayer, legacyLayer] = result.layers;
  expect(groupedLayer.props.data.map((feature: {id: string}) => feature.id)).toEqual(FEATURE_IDS);
  expect(
    groupedLayer.props.data.map(
      (feature: {properties: {__row: number}}) => feature.properties.__row
    )
  ).toEqual([0, 1]);
  expect(groupedLayer.props.data[0].geometry.coordinates.flat(3)).toEqual(CLOSED_XYZ.slice(0, 45));
  expect(legacyLayer.props.data).toEqual([
    {type: 'Feature', geometry: legacyFeature.geometry, properties: {label: 'original', __row: 1}}
  ]);
  expect(parseJson.mock.calls).toEqual([
    ['legacy', 'geometry', 0],
    ['legacy', 'geometry', 1]
  ]);

  const filtered = buildViewerLayers([specs[0]], {
    ...context,
    filters: [
      {
        id: 'first-center',
        type: 'polygon',
        enabled: true,
        datasetIds: ['grouped'],
        fieldNames: [],
        layerIds: ['grouped'],
        value: {
          type: 'Polygon',
          coordinates: [
            [
              [-0.001, 0],
              [0, 0],
              [0, 0.002],
              [-0.001, 0.002],
              [-0.001, 0]
            ]
          ]
        }
      }
    ]
  });
  expect(filtered.layers[0].props.data.map((feature: {id: string}) => feature.id)).toEqual([
    FEATURE_IDS[0]
  ]);
});

test.each([
  'interleaved',
  'separated'
] as const)('uses the resident mean for grouped %s polygons and the bounding-box midpoint for legacy JSON', storage => {
  const vertices = makeTriangleVertices();
  vertices[0].position = [0, 0, 0];
  vertices[1].position = [6, 0, 11];
  vertices[2].position = [0, 3, 22];
  const {table} = assembleKeplerGroupedPolygons(makeVertexTable(vertices), VERTEX_COLUMNS);
  const encoded = convertGeoArrowGeometry(table, 'geoarrow.multipolygon', {
    geometryColumn: 'geometry',
    coordinates: storage,
    dimension: 'xyz'
  });
  const coordinateType =
    encoded.getChild('geometry')!.data[0].children[0].children[0].children[0].type;
  expect(arrow.DataType.isStruct(coordinateType)).toBe(storage === 'separated');
  const resident = preparePublishedGeometry(encoded, 'geometry');
  expect(Array.from(resident.batches[0].representative!.positions)).toEqual([2, 1]);
  const grouped = createViewerDataset('grouped', encoded);
  const geometry = grouped.readGroupedPolygon('geometry', 0)?.feature.geometry;
  expect(geometry?.coordinates).toEqual([
    [
      [
        [0, 0, 0],
        [6, 0, 11],
        [0, 3, 22],
        [0, 0, 0]
      ]
    ]
  ]);
  const legacy = createViewerDataset(
    'legacy',
    arrow.tableFromArrays({
      geometry: [JSON.stringify(geometry)]
    })
  );
  const layers = [grouped, legacy].map(
    dataset =>
      readViewerLayer({
        id: dataset.datasetId,
        type: 'geojson',
        config: {dataId: dataset.datasetId, columns: {geojson: 'geometry'}}
      })!
  );
  const result = buildViewerLayers(layers, {
    datasets: new Map([
      ['grouped', grouped],
      ['legacy', legacy]
    ]),
    currentTime: 0,
    parseJson: () => geometry,
    filters: [
      {
        id: 'mean-only',
        type: 'polygon',
        enabled: true,
        datasetIds: ['grouped', 'legacy'],
        layerIds: ['grouped', 'legacy'],
        fieldNames: [],
        value: {
          type: 'Polygon',
          coordinates: [
            [
              [1.9, 0.9],
              [2.1, 0.9],
              [2.1, 1.1],
              [1.9, 1.1],
              [1.9, 0.9]
            ]
          ]
        }
      }
    ]
  });
  expect(result.layers[0].props.data.map((feature: {id: string}) => feature.id)).toEqual(['17']);
  expect(result.layers[1].props.data).toEqual([]);
});
