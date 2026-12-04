// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import * as arrow from 'apache-arrow';
import oracleInput from './overture-transportation-oracle-input.json';
import type {OvertureTransportationExtractProps} from '../../../src/gpu-network/transportation-extract/index';

type Position = readonly [number, number];
type When = {
  heading?: 'forward' | 'backward';
  mode?: string[];
  during?: string;
};
type Scope = {between?: number[]; when?: When};
type Speed = {value: number; unit: string};
type AccessRule = Scope & {access_type: string};
type SpeedRule = Scope & {max_speed?: Speed; min_speed?: Speed; is_max_speed_variable?: boolean};
type TurnRule = Scope & {
  sequence: {connector_id: string; segment_id: string}[];
  final_heading: string;
};

export type ConnectorRow = {
  id: string;
  geometry: Position | null;
  version?: number;
  theme?: string;
  type?: string;
};
export type SegmentRow = {
  id: string;
  geometry: Position[] | null;
  connectors: {connector_id: string; at?: number}[];
  subtype?: string;
  access_restrictions?: AccessRule[];
  speed_limits?: SpeedRule[];
  prohibited_transitions?: TurnRule[];
};

const TICK = 1 / 1024;
const EQUATORIAL_TICK_METERS = ((6378137 * Math.PI) / 180) * TICK;
const MERIDIAN_TICK_METERS = EQUATORIAL_TICK_METERS * (1 - (2 - 1 / 298.257223563) / 298.257223563);
const MPH_10 = 4.4704;

function position(ticks: number, northTicks = 0): Position {
  return [ticks * TICK, northTicks * TICK];
}

// Both the Arrow fixture and the independent NetworkX generator use these original rows.
const input = oracleInput as unknown as {
  profile: Pick<
    OvertureTransportationExtractProps,
    'travelModes' | 'defaultAccess' | 'defaultSpeedMetersPerSecond'
  >;
  cases: Record<'via' | 'interior', {segments: SegmentRow[]; connectors: ConnectorRow[]}>;
};

export const PROFILE = input.profile;
export const {segments: SEGMENTS, connectors: CONNECTORS} = input.cases.via;
export const {segments: INTERIOR_SEGMENTS, connectors: INTERIOR_CONNECTORS} = input.cases.interior;

export const INTERIOR_ROUTES = [
  {
    from: 'A',
    to: 'K',
    unrestricted: 0.3 * EQUATORIAL_TICK_METERS,
    restricted: 0.3 * EQUATORIAL_TICK_METERS
  },
  {
    from: 'B',
    to: 'K',
    unrestricted: 0.3 * EQUATORIAL_TICK_METERS,
    restricted: 0.4 * EQUATORIAL_TICK_METERS
  }
] as const;

function list(name: string, type: arrow.DataType) {
  return new arrow.List(new arrow.Field(name, type, true));
}

function struct(fields: Record<string, arrow.DataType>) {
  return new arrow.Struct(
    Object.entries(fields).map(([name, type]) => new arrow.Field(name, type, true))
  );
}

const STRING = new arrow.Utf8();
const INTEGER = new arrow.Int32();
const REAL = new arrow.Float64();
const POINT = new arrow.FixedSizeList(2, new arrow.Field('xy', REAL, false));
const LINE = list('vertices', POINT);
const CONDITION_COLUMNS = {
  heading: STRING,
  mode: list('item', STRING),
  during: STRING,
  using: list('item', STRING),
  recognized: list('item', STRING),
  vehicle: list('item', struct({dimension: STRING, comparison: STRING, value: REAL, unit: STRING}))
};
const SCOPE = {when: struct(CONDITION_COLUMNS), between: list('item', REAL)};
const SPEED = struct({value: INTEGER, unit: STRING});
const FEATURE_COLUMNS = {id: STRING, theme: STRING, type: STRING, version: INTEGER};
const ROAD_COLUMNS = {
  ...FEATURE_COLUMNS,
  subtype: STRING,
  connectors: list('item', struct({connector_id: STRING, at: REAL})),
  access_restrictions: list('item', struct({...SCOPE, access_type: STRING})),
  speed_limits: list(
    'item',
    struct({
      ...SCOPE,
      max_speed: SPEED,
      min_speed: SPEED,
      is_max_speed_variable: new arrow.Bool()
    })
  ),
  prohibited_transitions: list(
    'item',
    struct({
      ...SCOPE,
      final_heading: STRING,
      sequence: list('item', struct({connector_id: STRING, segment_id: STRING}))
    })
  )
};

/** WKB is used only to construct original tiny test inputs equivalent to GeoParquet loader output. */
function wkb(positions: readonly Position[], line: boolean): Uint8Array {
  const header = line ? 9 : 5;
  const bytes = new Uint8Array(header + 16 * positions.length);
  const words = new DataView(bytes.buffer);
  words.setUint8(0, 1);
  words.setUint32(1, line ? 2 : 1, true);
  if (line) words.setUint32(5, positions.length, true);
  positions.forEach(([longitude, latitude], index) => {
    words.setFloat64(header + 16 * index, longitude, true);
    words.setFloat64(header + 16 * index + 8, latitude, true);
  });
  return bytes;
}

function table(
  rows: readonly Record<string, unknown>[],
  columns: Record<string, arrow.DataType>,
  line: boolean,
  serialized: boolean,
  crs: string | null,
  footerCRS: unknown
): arrow.Table {
  const geometryType = serialized ? new arrow.Binary() : line ? LINE : POINT;
  const encoding = line ? 'geoarrow.linestring' : 'geoarrow.point';
  const metadata =
    serialized || footerCRS !== undefined
      ? new Map([
          [
            'geo',
            JSON.stringify({
              version: '1.1.0',
              primary_column: 'geometry',
              columns: {
                geometry: {
                  encoding: serialized ? 'WKB' : line ? 'linestring' : 'point',
                  geometry_types: [line ? 'LineString' : 'Point'],
                  ...(footerCRS === undefined ? {} : {crs: footerCRS})
                }
              }
            })
          ]
        ])
      : undefined;
  const schema = new arrow.Schema(
    [
      ...Object.entries(columns).map(([name, type]) => new arrow.Field(name, type, true)),
      new arrow.Field(
        'geometry',
        geometryType,
        true,
        serialized
          ? undefined
          : new Map([
              ['ARROW:extension:name', encoding],
              ['ARROW:extension:metadata', JSON.stringify({crs})]
            ])
      )
    ],
    metadata
  );
  if (rows.length === 0) return new arrow.Table(schema, []);
  const children = schema.fields.map(field => {
    const builder = arrow.makeBuilder({type: field.type, nullValues: [null, undefined]});
    for (const row of rows) builder.append(row[field.name]);
    return builder.finish().toVector().data[0];
  });
  return new arrow.Table(schema, [
    new arrow.RecordBatch(
      schema,
      arrow.makeData({type: new arrow.Struct(schema.fields), length: rows.length, children})
    )
  ]);
}

export function fixtureProps(
  segments: readonly SegmentRow[] = SEGMENTS,
  connectors: readonly ConnectorRow[] = CONNECTORS,
  {
    serialized = false,
    crs = 'OGC:CRS84',
    footerCRS,
    partitionFile = false,
    projectAccessCondition
  }: {
    serialized?: boolean;
    crs?: string | null;
    footerCRS?: unknown;
    partitionFile?: boolean;
    projectAccessCondition?: 'when' | 'during';
  } = {}
): OvertureTransportationExtractProps {
  const selectColumns = (columns: Record<string, arrow.DataType>) =>
    Object.fromEntries(
      Object.entries(columns).filter(
        ([name]) => !partitionFile || (name !== 'theme' && name !== 'type')
      )
    );
  const roads = selectColumns(ROAD_COLUMNS);
  if (projectAccessCondition) {
    const {during: _during, ...conditions} = CONDITION_COLUMNS;
    roads['access_restrictions'] = list(
      'item',
      struct({
        access_type: STRING,
        between: SCOPE.between,
        ...(projectAccessCondition === 'during' ? {when: struct(conditions)} : {})
      })
    );
  }
  return {
    schemaVersion: 'v1.18.0',
    ...PROFILE,
    localOrigin: position(2),
    segments: table(
      segments.map(row => ({
        theme: 'transportation',
        type: 'segment',
        version: 5,
        subtype: 'road',
        ...row,
        geometry: serialized && row.geometry ? wkb(row.geometry, true) : row.geometry
      })),
      roads,
      true,
      serialized,
      crs,
      footerCRS
    ),
    connectors: table(
      connectors.map(row => ({
        theme: 'transportation',
        type: 'connector',
        version: 1,
        ...row,
        geometry: serialized && row.geometry ? wkb([row.geometry], false) : row.geometry
      })),
      selectColumns(FEATURE_COLUMNS),
      false,
      serialized,
      crs,
      footerCRS
    )
  };
}

// Hand-labeled CSR edge oracle. Costs use equator arcs and the equatorial meridian radius,
// whose relative error on the two northward ticks is less than 2e-11.
const APPROACH = EQUATORIAL_TICK_METERS * (1 / 5 + 1 / 10);
const PARALLEL = (2 * EQUATORIAL_TICK_METERS) / 5;
const VIA_PIECE = EQUATORIAL_TICK_METERS / 10;
const EXIT = (2 * EQUATORIAL_TICK_METERS) / MPH_10;
const DETOUR = (6 * EQUATORIAL_TICK_METERS) / 10;
const CROSSING = (3 * EQUATORIAL_TICK_METERS + 2 * MERIDIAN_TICK_METERS) / 10;
const REVERSE = (2 * EQUATORIAL_TICK_METERS) / 10;

export const EXPECTED_NODES = ['A', 'B', 'C', 'D', 'E', 'J', 'X', 'Y', 'Z'];
export const EXPECTED_EDGES = [
  ['approach', 'A', 'B', 'forward', APPROACH],
  ['parallel', 'A', 'B', 'forward', PARALLEL],
  ['via', 'B', 'C', 'forward', VIA_PIECE],
  ['detour', 'B', 'E', 'forward', DETOUR],
  ['via', 'C', 'J', 'forward', VIA_PIECE],
  ['reverse', 'E', 'D', 'backward', REVERSE],
  ['exit', 'J', 'D', 'forward', EXIT],
  ['crossing', 'X', 'Y', 'forward', CROSSING],
  ['crossing', 'Y', 'X', 'backward', CROSSING]
] as const;
export const EXPECTED_RESTRICTIONS = [
  [0, 2, 4, 6],
  [0, 3]
];

export const ROUTES = [
  {
    from: 'A',
    to: 'D',
    unrestricted: APPROACH + 2 * VIA_PIECE + EXIT,
    restricted: PARALLEL + 2 * VIA_PIECE + EXIT,
    terminal: 'exit'
  },
  {
    from: 'B',
    to: 'D',
    unrestricted: 2 * VIA_PIECE + EXIT,
    restricted: 2 * VIA_PIECE + EXIT,
    terminal: 'exit'
  },
  {
    from: 'A',
    to: 'E',
    unrestricted: APPROACH + DETOUR,
    restricted: PARALLEL + DETOUR,
    terminal: 'detour'
  },
  {from: 'D', to: 'A', unrestricted: Infinity, restricted: Infinity},
  {from: 'A', to: 'X', unrestricted: Infinity, restricted: Infinity},
  {from: 'X', to: 'Y', unrestricted: CROSSING, restricted: CROSSING, terminal: 'crossing'}
] as const;
