// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  convertGeoArrowVectorCellToGeoJSON,
  GeoArrowBuilder,
  validateGeoArrowField
} from '@loaders.gl/core/geoarrow';
import {validateCapacity, validateRequirement} from '@luma-contributors/analysis/analysis-core';
import {
  computePolygonContiguityOnCPU,
  GPU_REDCAP_SSD_MAXIMUM_ROWS,
  preparePolygonContiguityTopology
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import * as arrow from 'apache-arrow';

export const TYPOLOGY_JOURNEY_ID = 'typology-journey';
export const TYPOLOGY_REGION_COUNT = 2;
export const TYPOLOGY_MINIMUM_REGION_SIZE = 2;
export const TYPOLOGY_COMPONENT_COUNT = 2;
export const TYPOLOGY_INDICATORS = [
  'Park area',
  'Bus frequency',
  'Shop count',
  'Constant'
] as const;
export const TYPOLOGY_CLASS_COLUMN = 'typologyClass';
const POLYGON_ENCODING = 'geoarrow.polygon';
const DISPLAY_CELL_DEGREES = 0.001;
// Subnormal storage or arithmetic may flush to zero on WebGPU.
const MINIMUM_NORMAL_FLOAT32 = 2 ** -126;

export type TypologyIndicatorRow = {
  id: string;
  values: readonly [number, number, number, number];
};

export type TypologyJourneyInput = {
  /** A loader-produced table with string `id` and native XY Polygon `geometry` columns. */
  neighborhoods: arrow.Table;
  indicatorRows: readonly TypologyIndicatorRow[];
};

type FixturePolygon = readonly (readonly (readonly number[])[])[];

/** Builds the original test polygons with the same public loaders.gl native builder as other inputs. */
export function makeTypologyFixtureTable(
  rows: readonly {id: string; polygon: FixturePolygon}[]
): arrow.Table {
  const geometry = GeoArrowBuilder.makeGeometryData(
    GeoArrowBuilder.buildGeometryArray(
      rows.map(({polygon}) => builder => {
        builder.beginPolygon(polygon.length);
        for (const ring of polygon) {
          builder.beginLinearRing(ring.length);
          for (const [longitude, latitude] of ring) builder.writeCoordinate(longitude, latitude);
        }
      }),
      {encoding: POLYGON_ENCODING}
    )
  );
  const ids = arrow.vectorFromArray(
    rows.map(row => row.id),
    new arrow.Utf8()
  );
  const schema = new arrow.Schema([
    new arrow.Field('id', ids.type, false),
    new arrow.Field(
      'geometry',
      geometry.type,
      true,
      new Map([['ARROW:extension:name', POLYGON_ENCODING]])
    )
  ]);
  return new arrow.Table(schema, {id: ids, geometry: arrow.makeVector(geometry)});
}

export function makeTypologySquare(column: number, row: number): FixturePolygon {
  const west = column * DISPLAY_CELL_DEGREES;
  const east = (column + 1) * DISPLAY_CELL_DEGREES;
  const south = row * DISPLAY_CELL_DEGREES;
  const north = (row + 1) * DISPLAY_CELL_DEGREES;
  return [
    [
      [west, south],
      [east, south],
      [east, north],
      [west, north],
      [west, south]
    ]
  ];
}

/** Original synthetic data. The independent table deliberately uses a different row order. */
export const TYPOLOGY_JOURNEY_FIXTURE: TypologyJourneyInput = {
  neighborhoods: makeTypologyFixtureTable([
    {id: 'Elm', polygon: makeTypologySquare(1, 0)},
    {id: 'Cedar', polygon: makeTypologySquare(2, 1)},
    {id: 'Grove', polygon: makeTypologySquare(1, 2)},
    {id: 'Alder', polygon: makeTypologySquare(0, 1)},
    {id: 'Forge', polygon: makeTypologySquare(2, 0)},
    {id: 'Birch', polygon: makeTypologySquare(1, 1)},
    {id: 'Dock', polygon: makeTypologySquare(0, 0)}
  ]),
  indicatorRows: [
    {id: 'Forge', values: [0, 84, 33, 7]},
    {id: 'Birch', values: [70, 102, 30, 7]},
    {id: 'No polygon', values: [5000, 900, 300, 8]},
    {id: 'Dock', values: [0, 84, 27, 7]},
    {id: 'Alder', values: [100, 96, 27, 7]},
    {id: 'Elm', values: [30, 78, 30, 7]},
    {id: 'Cedar', values: [100, 96, 33, 7]}
  ]
};

/** Prepares a stable-ID complete-case join and induced rook CSR from the original GeoArrow XY. */
export function prepareTypologyJourney(input: TypologyJourneyInput = TYPOLOGY_JOURNEY_FIXTURE) {
  const {indicatorRows, neighborhoods} = input;
  const polygonCount = neighborhoods.numRows;
  validateCapacity(
    TYPOLOGY_JOURNEY_ID,
    'neighborhoods length',
    polygonCount,
    TYPOLOGY_REGION_COUNT * TYPOLOGY_MINIMUM_REGION_SIZE,
    GPU_REDCAP_SSD_MAXIMUM_ROWS
  );
  const ids = neighborhoods.getChild('id');
  validateRequirement(
    TYPOLOGY_JOURNEY_ID,
    ids !== null,
    'neighborhoods must supply a string id column'
  );
  validateRequirement(
    TYPOLOGY_JOURNEY_ID,
    !neighborhoods.getChild(TYPOLOGY_CLASS_COLUMN),
    'neighborhoods must reserve the typologyClass output column'
  );
  const polygons = neighborhoods.getChild('geometry');
  const field = neighborhoods.schema.fields.find(candidate => candidate.name === 'geometry');
  const polygonField = field && validateGeoArrowField(field);
  validateRequirement(
    TYPOLOGY_JOURNEY_ID,
    polygons !== null &&
      polygonField?.valid === true &&
      polygonField.info?.encoding === POLYGON_ENCODING &&
      polygonField.info.dimension === 'xy',
    'neighborhoods geometry must be a native XY GeoArrow Polygon column'
  );
  const topology = preparePolygonContiguityTopology({
    metadata: {rowCount: polygonCount, invalidRows: []},
    batches: [{id: TYPOLOGY_JOURNEY_ID, rowCount: polygonCount, sourceRowOffset: 0, polygons}]
  });
  validateRequirement(
    TYPOLOGY_JOURNEY_ID,
    topology.geometryMask.every(valid => valid === 1),
    'neighborhoods geometry must contain a nonempty polygon with finite XY and three distinct vertices per ring'
  );
  const originalWeights = computePolygonContiguityOnCPU(topology, {
    criterion: 'rook',
    capacity: polygonCount * (polygonCount - 1)
  });

  const indicatorsById = new Map<string, TypologyIndicatorRow['values']>();
  for (const {id, values} of indicatorRows) {
    validateRequirement(
      TYPOLOGY_JOURNEY_ID,
      id.length > 0 && !indicatorsById.has(id),
      'indicatorRows IDs must be nonempty and unique'
    );
    validateRequirement(
      TYPOLOGY_JOURNEY_ID,
      values.length === TYPOLOGY_INDICATORS.length,
      'indicatorRows values must have exactly four indicators'
    );
    indicatorsById.set(id, [...values]);
  }

  const neighborhoodIds = new Set<string>();
  const geometry = Array.from({length: polygonCount}, (_, sourceRow) => {
    const id: unknown = ids.get(sourceRow);
    validateRequirement(
      TYPOLOGY_JOURNEY_ID,
      typeof id === 'string' && id.length > 0 && !neighborhoodIds.has(id),
      'neighborhoods IDs must be nonempty and unique strings'
    );
    neighborhoodIds.add(id);
    const geometry = convertGeoArrowVectorCellToGeoJSON(polygons, sourceRow, POLYGON_ENCODING);
    validateRequirement(
      TYPOLOGY_JOURNEY_ID,
      geometry?.type === 'Polygon',
      'neighborhoods geometry must decode to a Polygon on every row'
    );
    const values = indicatorsById.get(id);
    const indicators = values?.every(value => Number.isFinite(value)) ? values : null;
    return {id, sourceRow, polygon: geometry.coordinates, indicators};
  });
  const joined = geometry
    .flatMap(neighborhood =>
      neighborhood.indicators ? [{...neighborhood, indicators: neighborhood.indicators}] : []
    )
    .sort((left, right) => (left.id < right.id ? -1 : 1));
  validateCapacity(
    TYPOLOGY_JOURNEY_ID,
    'complete neighborhoods count',
    joined.length,
    TYPOLOGY_REGION_COUNT * TYPOLOGY_MINIMUM_REGION_SIZE,
    GPU_REDCAP_SSD_MAXIMUM_ROWS
  );

  // Subtract in binary64 before upload. Translation preserves z-scores and rescues differences
  // smaller than one float32 ULP at the original column's magnitude.
  const packColumn = (column: number) => {
    const origin = joined[0].indicators[column];
    return Float32Array.from(joined, ({indicators}) => {
      const difference = indicators[column] - origin;
      const packed = Math.fround(difference);
      validateRequirement(
        TYPOLOGY_JOURNEY_ID,
        difference === 0 || (Number.isFinite(packed) && Math.abs(packed) >= MINIMUM_NORMAL_FLOAT32),
        'indicatorRows nonzero differences from the first matched row must fit normal float32'
      );
      return packed;
    });
  };
  const columns = [packColumn(0), packColumn(1), packColumn(2), packColumn(3)] as const;

  const rowsBySource = new Map(joined.map(({sourceRow}, row) => [sourceRow, row]));
  const offsets = [0];
  const neighbors: number[] = [];
  for (const {sourceRow} of joined) {
    const adjacent: number[] = [];
    for (
      let slot = originalWeights.offsets[sourceRow];
      slot < originalWeights.offsets[sourceRow + 1];
      slot++
    ) {
      const neighbor = rowsBySource.get(originalWeights.neighbors[slot]);
      if (neighbor !== undefined) adjacent.push(neighbor);
    }
    neighbors.push(...adjacent.sort((left, right) => left - right));
    offsets.push(neighbors.length);
  }

  return {
    neighborhoods,
    geometry,
    joined,
    columns,
    offsets: Uint32Array.from(offsets),
    neighbors: Uint32Array.from(neighbors)
  };
}
