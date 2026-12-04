// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {COPCTileSource, COPCWriter} from '@loaders.gl/tiles-3d/copc/bundled';
import type {COPCPointCloudPagesProps} from '../../../src/pointcloud-analysis/copc-pages/index';
import type {LASPointCloudFrame} from '../../../src/pointcloud-analysis/las-columns/index';

export const FILE_ORIGIN = [800_000, 4_500_000, 120] as const;
export const SPATIAL_CONTEXT = {
  coordinateSpace: 'planar',
  metric: 'native',
  units: 'meters',
  axisMetersPerUnit: [1, 1, 1]
} as const satisfies COPCPointCloudPagesProps['spatialContext'];

const SCALE: [number, number, number] = [1 / 1024, 1 / 512, 1 / 256];

// EPSG:3857's spherical conversion and Cartesian metre axes for the on-file CRS fixture.
export const PROJECTED_WKT = `PROJCRS["WGS 84 / Pseudo-Mercator",
  BASEGEOGCRS["WGS 84",
    DATUM["World Geodetic System 1984",
      ELLIPSOID["WGS 84",6378137,298.257223563,LENGTHUNIT["metre",1]]],
    PRIMEM["Greenwich",0,ANGLEUNIT["degree",0.0174532925199433]],ID["EPSG",4326]],
  CONVERSION["Popular Visualisation Pseudo-Mercator",
    METHOD["Popular Visualisation Pseudo Mercator",ID["EPSG",1024]],
    PARAMETER["Latitude of natural origin",0,ANGLEUNIT["degree",0.0174532925199433]],
    PARAMETER["Longitude of natural origin",0,ANGLEUNIT["degree",0.0174532925199433]],
    PARAMETER["False easting",0,LENGTHUNIT["metre",1]],
    PARAMETER["False northing",0,LENGTHUNIT["metre",1]]],
  CS[Cartesian,2],
  AXIS["easting (X)",east,ORDER[1],LENGTHUNIT["metre",1]],
  AXIS["northing (Y)",north,ORDER[2],LENGTHUNIT["metre",1]],ID["EPSG",3857]]`;

/** Allows rounding in the degree-offset float32 storage and binary64 projection round trip. */
export const PROJECTED_POSITION_TOLERANCE_METERS = 2e-8;

// X, Y, Z relative to FILE_ORIGIN, then Classification, Intensity, ReturnNumber,
// NumberOfReturns and GpsTime. Points zero and four share XYZ and have distinct LAS dimensions.
export const REFERENCE_ROWS = [
  [7 / 1024, 3 / 512, 1 / 256, 5, 65535, 3, 4, 350000.125],
  [-8 / 1024, -8 / 512, -4 / 256, 2, 267, 2, 2, 350000.125244140625],
  [16 / 1024, 8 / 512, 4 / 256, 6, 400, 1, 5, 350000.12548828125],
  [-16 / 1024, -8 / 512, -4 / 256, 9, 0, 1, 1, 350000.125732421875],
  [7 / 1024, 3 / 512, 1 / 256, 3, 42, 2, 3, 350000.1259765625]
] as const;

// Two evenly spaced root samples of five are rows one and three. Every remaining row lies
// above the source cube midpoint on all three axes, in child 1-1-1-1, in file record order.
export const REFERENCE_PAGES = [
  {nodeId: '0-0-0-0', nodeRowOffset: 0, rows: [REFERENCE_ROWS[1], REFERENCE_ROWS[3]]},
  {nodeId: '1-1-1-1', nodeRowOffset: 0, rows: [REFERENCE_ROWS[0], REFERENCE_ROWS[2]]},
  {nodeId: '1-1-1-1', nodeRowOffset: 2, rows: [REFERENCE_ROWS[4]]}
] as const;

export const REFERENCE_BOUNDS = [
  [799999.984375, 4499999.984375, 119.984375],
  [800000.015625, 4500000.015625, 120.015625]
];

export function makeCOPCFixture(wkt?: string): ArrayBuffer {
  return COPCWriter.encodeSync(
    {
      schema: {fields: [], metadata: {}},
      topology: 'point-list',
      mode: 0,
      attributes: {
        POSITION: {
          value: new Float64Array(REFERENCE_ROWS.flatMap(row => toAbsolute(row).slice(0, 3))),
          size: 3
        },
        classification: {value: Uint8Array.from(REFERENCE_ROWS, row => row[3]), size: 1},
        intensity: {value: Uint16Array.from(REFERENCE_ROWS, row => row[4]), size: 1},
        returnNumber: {value: Uint8Array.from(REFERENCE_ROWS, row => row[5]), size: 1},
        numberOfReturns: {value: Uint8Array.from(REFERENCE_ROWS, row => row[6]), size: 1},
        gpsTime: {value: Float64Array.from(REFERENCE_ROWS, row => row[7]), size: 1}
      }
    },
    {
      copc: {
        pointDataRecordFormat: 6,
        scale: SCALE,
        offset: [...FILE_ORIGIN],
        nodePointLimit: 2,
        maximumDepth: 1,
        wkt
      }
    }
  );
}

export function makeCOPCSource(bytes = makeCOPCFixture()): COPCTileSource {
  return new COPCTileSource(new Blob([bytes]), {copc: {rangeChunkSize: 17, rangeConcurrency: 1}});
}

export function toAbsolute(
  row: readonly number[],
  origin: LASPointCloudFrame['origin'] = FILE_ORIGIN
): number[] {
  return [row[0] + origin[0], row[1] + origin[1], row[2] + origin[2], ...row.slice(3)];
}

export function getAbsoluteBounds(rows: readonly (readonly number[])[]): number[][] {
  const columns = [0, 1, 2].map(axis => rows.map(row => row[axis]));
  return [columns.map(values => Math.min(...values)), columns.map(values => Math.max(...values))];
}

type PackedPointColumns = {
  positions: ArrayLike<number>;
  classifications?: ArrayLike<number>;
  intensity?: ArrayLike<number>;
  returnNumber?: ArrayLike<number>;
  numberOfReturns?: ArrayLike<number>;
  gpsTime?: ArrayLike<number>;
};

/** Read the LAS view ABI for comparison with dimension rows, including both GPS time words. */
export function readCOPCRows(columns: PackedPointColumns): number[][] {
  const {positions, classifications, intensity, returnNumber, numberOfReturns, gpsTime} = columns;
  if (!classifications || !intensity || !returnNumber || !numberOfReturns || !gpsTime) {
    throw new Error('COPC reference requires every requested point attribute');
  }
  const time = new DataView(new ArrayBuffer(8));
  return Array.from({length: positions.length / 3}, (_, row) => {
    time.setUint32(0, gpsTime[row * 2], true);
    time.setUint32(4, gpsTime[row * 2 + 1], true);
    return [
      positions[row * 3],
      positions[row * 3 + 1],
      positions[row * 3 + 2],
      classifications[row],
      intensity[row],
      returnNumber[row],
      numberOfReturns[row],
      time.getFloat64(0, true)
    ];
  });
}

/** Only used on this synthetic fixture, where intensity is unique even for the coincident rows. */
export function sortedFixtureRows(rows: number[][]): number[][] {
  return [...rows].sort((first, second) => first[4] - second[4]);
}
