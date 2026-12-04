// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {convertGeoArrowVectorCellToGeoJSON} from '@loaders.gl/core/geoarrow';
import {WKBBuilder} from '@loaders.gl/core/arrow-geometry';
import {MVTSource, MVTWriter} from '@loaders.gl/mvt';
import {GeoParquetLoader, ParquetWriter} from '@loaders.gl/tables/parquet/bundled';
import * as arrow from 'apache-arrow';
import type {
  DecodedTileFeature,
  TileFeatureMergePlanProps,
  TileFeatureMergeTile
} from '../../../src/geospatial-analysis/tile-feature-merge/tile-feature-merge-plan';

type Position = readonly [number, number];
type MultiPolygon = readonly (readonly (readonly Position[])[])[];

function rectangle(west: number, south: number, east: number, north: number): Position[] {
  return [
    [west, south],
    [east, south],
    [east, north],
    [west, north],
    [west, south]
  ];
}

/** Independently specified whole geometry. The courtyard spans the x = 8 seam. */
export const WHOLE_FOOTPRINT: MultiPolygon = [
  [rectangle(4, 2, 12, 10), rectangle(6, 4, 10, 8).reverse()],
  [rectangle(13, 2, 14, 3)]
];

function makeFeature(
  polygons: MultiPolygon,
  toTile: (position: Position) => Position,
  id: unknown = 'parcel/42',
  layerName: unknown = 'buildings'
): DecodedTileFeature {
  return {
    id,
    properties: {layerName},
    geometry: {
      type: 'MultiPolygon',
      coordinates: polygons.map(polygon => polygon.map(ring => ring.map(toTile)))
    }
  };
}

export function makeTileFootprintFixture(): TileFeatureMergePlanProps {
  const left = makeFeature(
    [
      [rectangle(4, 2, 10, 10), rectangle(6, 4, 9, 8).reverse()],
      [rectangle(9, 0, 10, 1)] // Buffer-only artifact that must not become a part.
    ],
    ([x, y]) => [x / 2, (12 - y) / 2]
  );
  const right = makeFeature(
    [[rectangle(6, 2, 12, 10), rectangle(7, 4, 10, 8).reverse()], [rectangle(13, 2, 14, 3)]],
    ([x, y]) => [x - 8, y]
  );
  return {
    vertexTolerance: 1 / 16,
    tiles: [
      {
        provider: 'reference',
        tileId: 'left',
        coreBounds: [0, 0, 4, 6],
        coordinates: 'planar',
        featureIdIsStable: true,
        transform: {scale: [2, -2], translation: [0, 12]},
        data: {features: [{geometry: null}, left]}
      },
      {
        provider: 'reference',
        tileId: 'right',
        coreBounds: [0, 0, 8, 12],
        coordinates: 'planar',
        featureIdIsStable: true,
        transform: {scale: [1, 1], translation: [8, 0]},
        data: [right, right]
      }
    ]
  };
}

/** The upper connecting strip is outside the core. The two arms survive as disconnected parts. */
export function makeConcaveTileFixture(): TileFeatureMergePlanProps {
  const ring: Position[] = [
    [0, 0],
    [2, 0],
    [2, 3],
    [4, 3],
    [4, 0],
    [6, 0],
    [6, 4],
    [0, 4],
    [0, 0]
  ];
  return {
    vertexTolerance: 1 / 16,
    tiles: [
      {
        provider: 'reference',
        tileId: 'concave',
        coreBounds: [0, 0, 6, 2],
        coordinates: 'planar',
        data: [{geometry: {type: 'Polygon', coordinates: [ring]}}]
      }
    ]
  };
}

export const CLIPPED_CONCAVE_FOOTPRINT: MultiPolygon = [
  [rectangle(0, 0, 2, 2)],
  [rectangle(4, 0, 6, 2)]
];

export function makeObliqueSeamFixture(split: boolean): TileFeatureMergePlanProps {
  const footprint = makeFeature(
    [
      [
        [
          [0, -2],
          [4, -2],
          [4, 1],
          [0, 0],
          [0, -2]
        ]
      ]
    ],
    position => position
  );
  const wholeTile: TileFeatureMergeTile = {
    provider: 'reference',
    tileId: 'whole',
    coreBounds: [0, -2, 4, 2],
    coordinates: 'planar',
    featureIdIsStable: true,
    data: [footprint]
  };
  return {
    vertexTolerance: 1,
    tiles: split
      ? [
          {...wholeTile, tileId: 'left', coreBounds: [0, -2, 2, 2]},
          {...wholeTile, tileId: 'right', coreBounds: [2, -2, 4, 2]}
        ]
      : [wholeTile]
  };
}

export const OBLIQUE_HOT_PIXEL_FOOTPRINT: MultiPolygon = [
  [
    [
      [0, 0],
      [5, 2],
      [2, 1],
      [0, 2],
      [0, 0]
    ]
  ]
];

export function makeObliqueHotPixelFixture(): TileFeatureMergePlanProps {
  return {
    vertexTolerance: 1,
    tiles: [
      {
        provider: 'reference',
        tileId: 'whole-oblique',
        coreBounds: [-1, -1, 6, 3],
        coordinates: 'planar',
        featureIdIsStable: true,
        data: [makeFeature(OBLIQUE_HOT_PIXEL_FOOTPRINT, position => position)]
      }
    ]
  };
}

export function makeRectangleTile(
  tileId: string,
  featureId: number,
  bounds: readonly [number, number, number, number],
  featureIdIsStable = true
): TileFeatureMergeTile {
  return {
    provider: 'reference',
    tileId,
    coreBounds: [0, 0, 16, 16],
    coordinates: 'planar',
    featureIdIsStable,
    data: [makeFeature([[rectangle(...bounds)]], position => position, featureId)]
  };
}

/** Source-facing test fixture with the full loadOptions bag and an in-memory tile response. */
export async function readLocalMVTFixture(): Promise<TileFeatureMergeTile> {
  const bytes = MVTWriter.encodeSync(
    [
      {
        type: 'Feature',
        id: 7,
        properties: {providerId: 'parcel/7'},
        geometry: {type: 'Polygon', coordinates: [rectangle(0.25, 0.25, 0.75, 0.75)]}
      }
    ],
    {mvt: {layerName: 'buildings', version: 2, extent: 4096}}
  );
  const source = MVTSource.createDataSource('https://fixture.invalid/{z}/{x}/{y}.pbf', {
    core: {
      loadOptions: {
        core: {
          fetch: async (url: string) =>
            url.endsWith('tilejson.json') ? new Response(null, {status: 404}) : new Response(bytes)
        },
        mvt: {shape: 'geojson-table', coordinates: 'local', layerProperty: 'layerName'}
      }
    }
  });
  const decoded = await source.getVectorTile({x: 0, y: 0, z: 0, layers: []});
  if (
    decoded === null ||
    typeof decoded !== 'object' ||
    !('features' in decoded) ||
    !Array.isArray(decoded.features)
  ) {
    throw new Error('Expected a decoded geojson-table from MVTSource');
  }
  return {
    provider: 'reference',
    tileId: '0/0/0',
    coreBounds: [0, 0, 1, 1],
    coordinates: 'planar',
    transform: {scale: [4, -4], translation: [8, 4]},
    data: {features: decoded.features}
  };
}

/** Read the actual uncut geometry through loaders.gl from a small in-memory GeoParquet file. */
export async function readWholeFootprintGeoParquet(): Promise<MultiPolygon> {
  const {values} = WKBBuilder.buildGeometryArray([
    builder => {
      builder.beginMultiPolygon(WHOLE_FOOTPRINT.length);
      for (const polygon of WHOLE_FOOTPRINT) {
        builder.beginPolygon(polygon.length);
        for (const ring of polygon) {
          builder.beginLinearRing(ring.length);
          for (const [x, y] of ring) builder.writeCoordinate(x, y);
        }
      }
    }
  ]);
  const rows = new arrow.Table({geometry: arrow.vectorFromArray([values], new arrow.Binary())});
  const schema = new arrow.Schema(
    rows.schema.fields,
    new Map([
      [
        'geo',
        JSON.stringify({
          version: '1.1.0',
          primary_column: 'geometry',
          columns: {geometry: {encoding: 'WKB', geometry_types: ['MultiPolygon'], crs: null}}
        })
      ]
    ])
  );
  const bytes = await ParquetWriter.encode(new arrow.Table(schema, rows.batches), {
    parquet: {dictionary: false, rowGroupSize: 1, columnEncodings: {geometry: 'PLAIN'}}
  });
  const table = await GeoParquetLoader.parse(bytes, {
    parquet: {shape: 'arrow', preserveBinary: true}
  });
  if (!('getChild' in table) || table.numRows !== 1 || !table.schema.metadata.has('geo')) {
    throw new Error('Expected the one-row GeoParquet geometry table');
  }
  return readMultiPolygon(table, 'geoarrow.wkb');
}

export function readMultiPolygon(
  table: arrow.Table,
  encoding: 'geoarrow.wkb' | 'geoarrow.multipolygon',
  row = 0
): MultiPolygon {
  const column = table.getChild('geometry');
  const geometry = column && convertGeoArrowVectorCellToGeoJSON(column, row, encoding);
  if (geometry?.type !== 'MultiPolygon') throw new Error('Expected one XY MultiPolygon geometry');
  return geometry.coordinates.map(polygon =>
    polygon.map(ring =>
      ring.map(position => {
        if (position.length !== 2 || !position.every(Number.isFinite)) {
          throw new Error('Expected finite XY coordinates');
        }
        return [position[0], position[1]] as const;
      })
    )
  );
}

/** Orthogonal integer fixture comparison, invariant to ring start, order and edge subdivision. */
export function measureFootprint(polygons: MultiPolygon) {
  const components: string[] = [];
  let area = 0;
  for (const polygon of polygons) {
    const boundaries: string[][] = [];
    for (let ringRow = 0; ringRow < polygon.length; ringRow++) {
      const boundary: string[] = [];
      const ring = polygon[ringRow];
      let doubledArea = 0;
      if (ring.length < 4 || ring[0][0] !== ring.at(-1)?.[0] || ring[0][1] !== ring.at(-1)?.[1]) {
        throw new Error('Expected a closed ring');
      }
      for (let vertex = 1; vertex < ring.length; vertex++) {
        const [fromX, fromY] = ring[vertex - 1];
        const [toX, toY] = ring[vertex];
        if (![fromX, fromY, toX, toY].every(Number.isInteger) || (fromX !== toX && fromY !== toY)) {
          throw new Error('Expected an orthogonal integer lattice edge');
        }
        doubledArea += fromX * toY - toX * fromY;
        if (fromX !== toX) {
          for (let x = Math.min(fromX, toX); x < Math.max(fromX, toX); x++) {
            boundary.push(`horizontal/${x}/${fromY}`);
          }
        } else {
          for (let y = Math.min(fromY, toY); y < Math.max(fromY, toY); y++) {
            boundary.push(`vertical/${fromX}/${y}`);
          }
        }
      }
      area += ((ringRow === 0 ? 1 : -1) * Math.abs(doubledArea)) / 2;
      boundaries.push(boundary.sort());
    }
    const [shell, ...holes] = boundaries;
    components.push(JSON.stringify([shell, holes.map(hole => JSON.stringify(hole)).sort()]));
  }
  return {
    area,
    ringCounts: polygons.map(polygon => polygon.length).sort(),
    components: components.sort()
  };
}

/** Shoelace area for the oblique fixture. Component and ring orientation may vary. */
export function footprintArea(polygons: MultiPolygon): number {
  return polygons.reduce(
    (total, polygon) =>
      total +
      polygon.reduce((polygonArea, ring, ringIndex) => {
        let doubledArea = 0;
        for (let vertex = 0; vertex < ring.length; vertex++) {
          const [x, y] = ring[vertex];
          const [nextX, nextY] = ring[(vertex + 1) % ring.length];
          doubledArea += x * nextY - nextX * y;
        }
        return polygonArea + ((ringIndex === 0 ? 1 : -1) * Math.abs(doubledArea)) / 2;
      }, 0),
    0
  );
}

/** Independent ray crossing over clipped walks, including retraced core-edge connectors. */
export function clippedPartContains(
  geometry: {
    positions: readonly number[];
    polygonOffsets: readonly number[];
    ringOffsets: readonly number[];
  },
  polygon: number,
  [x, y]: Position
): boolean {
  let inside = false;
  for (
    let ring = geometry.polygonOffsets[polygon];
    ring < geometry.polygonOffsets[polygon + 1];
    ring++
  ) {
    const first = geometry.ringOffsets[ring];
    const end = geometry.ringOffsets[ring + 1];
    for (let vertex = first; vertex < end; vertex++) {
      const previous = vertex === first ? end - 1 : vertex - 1;
      const previousX = geometry.positions[2 * previous];
      const previousY = geometry.positions[2 * previous + 1];
      const vertexX = geometry.positions[2 * vertex];
      const vertexY = geometry.positions[2 * vertex + 1];
      if (
        previousY > y !== vertexY > y &&
        x < previousX + ((vertexX - previousX) * (y - previousY)) / (vertexY - previousY)
      ) {
        inside = !inside;
      }
    }
  }
  return inside;
}
