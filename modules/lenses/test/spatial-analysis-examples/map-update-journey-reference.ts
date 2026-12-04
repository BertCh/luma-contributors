// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {TileFeatureMergeResult} from '../../../analysis/src/gpu-spatial-analysis/tile-feature-merge/index';
import type {
  MapUpdateJourneyOptions,
  MapUpdateReference
} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/map-update-journey/map-update-inputs';

// Class 0 is '.', class 1 is '#', and 'x' is missing imagery. The first workshop
// pixel coincides with missing imagery. The raster oracle is independent of the production fixture.
const PREDICTION = [
  'x........x..',
  '...###......',
  '...###......',
  '...###......',
  '........##..',
  '........##..',
  '.##.........',
  '.##.........'
].join('');
const WIDTH = 12;
const HEIGHT = 8;
const SURVEY = [
  {id: 'old-workshop', bounds: [9, 0, 11, 2]},
  {id: 'east-warehouse', bounds: [8, 5, 10, 7]},
  {id: 'north-hall', bounds: [3, 1, 6, 4]}
] as const;
export const EXTRA_SURVEY = [
  {id: 'west-survey', bounds: [0, 2, 1, 3]},
  // Overlaps the previous feature. Both surveys need their own coverage count.
  {id: 'west-wide-survey', bounds: [0, 2, 2, 3]}
] as const;

export function referenceMapUpdate(maskHall = false) {
  const survey = maskHall ? [...SURVEY, ...EXTRA_SURVEY] : SURVEY;
  const referenceCells = survey.map(({bounds: [left, top, right, bottom]}) =>
    Array.from(
      {length: (right - left) * (bottom - top)},
      (_, index) =>
        (top + Math.floor(index / (right - left))) * WIDTH + left + (index % (right - left))
    )
  );
  const obscured = new Set(maskHall ? referenceCells[2] : []);
  const confusionMatrix = [0, 0, 0, 0];
  const labels = Array.from(PREDICTION, (classification, index) => {
    if (classification === 'x' || obscured.has(index)) return 0xffffffff;
    const predicted = Number(classification === '#');
    const observed = Number(referenceCells.some(cells => cells.includes(index)));
    confusionMatrix[2 * observed + predicted]++;
    return predicted;
  });
  const validity = labels.map(label => Number(label !== 0xffffffff));
  const remaining = new Set(labels.flatMap((label, cell) => (label === 1 ? [cell] : [])));
  const matched = new Set<number>();
  const predicted = [];
  for (const sourceCell of remaining) {
    const cells = [sourceCell];
    remaining.delete(sourceCell);
    for (const cell of cells) {
      const column = cell % WIDTH;
      const row = Math.floor(cell / WIDTH);
      for (const neighbor of [
        column > 0 ? cell - 1 : -1,
        column + 1 < WIDTH ? cell + 1 : -1,
        row > 0 ? cell - WIDTH : -1,
        row + 1 < HEIGHT ? cell + WIDTH : -1
      ]) {
        if (remaining.delete(neighbor)) cells.push(neighbor);
      }
    }
    // In this fixture a predicted component intersects at most one survey feature in pixel space.
    const reference = referenceCells.findIndex(surveyCells =>
      cells.some(cell => surveyCells.includes(cell))
    );
    if (reference >= 0) matched.add(reference);
    const columns = cells.map(cell => cell % WIDTH);
    const rows = cells.map(cell => Math.floor(cell / WIDTH));
    predicted.push({
      sourceCell,
      referenceId: reference >= 0 ? survey[reference].id : null,
      area: 4 * cells.length,
      bounds: [
        1024 + 2 * Math.min(...columns),
        2048 - 2 * (1 + Math.max(...rows)),
        1024 + 2 * (1 + Math.max(...columns)),
        2048 - 2 * Math.min(...rows)
      ]
    });
  }
  const observedCounts = referenceCells.map(
    cells => cells.filter(cell => validity[cell] === 1).length
  );
  const referenceObservations = survey.map(({id}, row) => ({
    referenceId: id,
    cellCount: referenceCells[row].length,
    validCellCount: observedCounts[row],
    withinWindow: true
  }));
  const missingReferenceIds = survey
    .filter((_, row) => !matched.has(row) && observedCounts[row] === referenceCells[row].length)
    .map(({id}) => id);
  const unobservedReferenceIds = survey
    .filter((_, row) => !matched.has(row) && observedCounts[row] === 0)
    .map(({id}) => id);
  const partiallyObservedReferenceIds = survey
    .filter(
      (_, row) =>
        !matched.has(row) &&
        observedCounts[row] > 0 &&
        observedCounts[row] < referenceCells[row].length
    )
    .map(({id}) => id);
  return {
    labels,
    validity,
    confusionMatrix,
    predicted,
    referenceObservations,
    missingReferenceIds,
    unobservedReferenceIds,
    partiallyObservedReferenceIds,
    objectCounts: [matched.size, missingReferenceIds.length, predicted.length - matched.size]
  };
}

export function tileReferenceId(featureId: string): string {
  return JSON.stringify(['fixture-provider', 'buildings', featureId]);
}

/** The materialized tile-merge contract has one MultiPolygon table row per stable identity. */
export function makeTileMergeReference(
  reference: Extract<MapUpdateReference, {kind: 'footprints'}>
): Extract<MapUpdateReference, {kind: 'tile-merge'}> {
  const count = reference.table.numRows;
  const status = {
    count,
    overflow: 0,
    candidateOverflow: 0,
    unresolvedCount: 0,
    approximation: 0,
    complete: 1
  };
  const merge: TileFeatureMergeResult = {
    table: reference.table,
    spatialContext: {coordinateSpace: 'planar', metric: 'native'},
    features: reference.featureIds.map((featureId, groupIndex) => ({
      groupIndex,
      identity: {provider: 'fixture-provider', layer: 'buildings', featureId},
      sources: []
    })),
    groups: reference.featureIds.map(() => ({
      count: 1,
      overflow: 0,
      candidateOverflow: 0,
      approximation: 0
    })),
    status
  };
  return {kind: 'tile-merge', id: reference.id, attribution: reference.attribution, merge};
}

// Original fixture encoded with libtiff 4 as one Deflate-compressed UInt16 tile. The IFD
// precedes the tile bytes. Pixel scale is (2, 2), tie point (1024, 2048), nodata 65535.
const COG_BYTES =
  'SUkqAAgAAAAQAAABAwABAAAADAAAAAEBAwABAAAACAAAAAIBAwABAAAAEAAAAAMBAwABAAAACAAAAAYBAwABAAAAAQAA' +
  'ABUBAwABAAAAAQAAABwBAwABAAAAAQAAAEIBAwABAAAAEAAAAEMBAwABAAAAEAAAAEQBBAABAAAAPAEAAEUBBAABAAAA' +
  'LQAAAFMBAwABAAAAAQAAAA6DDAADAAAAzgAAAIKEDAAGAAAA5gAAAK+HAwAQAAAAFgEAAIGkAgAGAAAANgEAAAAAAAAA' +
  'AAAAAAAAQAAAAAAAAABAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAACQQAAAAAAAAKBAAAAAAAAA' +
  'AAABAAEAAAADAAAEAAABAAEAAQQAAAEAAQAADAAAAQARDzY1NTM1AHic+/+fiwEV/geLwIAcWCwADJFVwQAXVeQREKaO' +
  'eHl0k9HNxy8/0gEAijYMYw==';

const WEB_MERCATOR = {
  type: 'ProjectedCRS',
  name: 'WGS 84 / Pseudo-Mercator',
  base_crs: {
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
    }
  },
  conversion: {
    name: 'Popular Visualisation Pseudo-Mercator',
    method: {name: 'Popular Visualisation Pseudo Mercator', id: {authority: 'EPSG', code: 1024}},
    parameters: [
      {
        name: 'Latitude of natural origin',
        value: 0,
        unit: 'degree',
        id: {authority: 'EPSG', code: 8801}
      },
      {
        name: 'Longitude of natural origin',
        value: 0,
        unit: 'degree',
        id: {authority: 'EPSG', code: 8802}
      },
      {name: 'False easting', value: 0, unit: 'metre', id: {authority: 'EPSG', code: 8806}},
      {name: 'False northing', value: 0, unit: 'metre', id: {authority: 'EPSG', code: 8807}}
    ]
  },
  coordinate_system: {
    subtype: 'Cartesian',
    axis: [
      {name: 'Easting', abbreviation: 'X', direction: 'east', unit: 'metre'},
      {name: 'Northing', abbreviation: 'Y', direction: 'north', unit: 'metre'}
    ]
  },
  id: {authority: 'EPSG', code: 3857}
};

export const MAP_UPDATE_COG_URL = 'https://map-update.test/window.tif';

export function mapUpdateCogOptions(options: MapUpdateJourneyOptions): MapUpdateJourneyOptions {
  return {
    ...options,
    imagery: {
      kind: 'cog',
      id: 'synthetic:map-update-cog',
      attribution: 'Original tiled GeoTIFF fixture',
      url: MAP_UPDATE_COG_URL,
      provider: 'Map update fixture',
      band: 0,
      window: [0, 0, 12, 8]
    },
    projectedCRS: {identifier: 'EPSG:3857', definition: WEB_MERCATOR}
  };
}

export function getMapUpdateCogRange(url: RequestInfo | URL, init?: RequestInit) {
  if (String(url) !== MAP_UPDATE_COG_URL)
    throw new Error(`Unexpected fixture request ${String(url)}`);
  const range = /^bytes=(\d+)-(\d+)$/.exec(new Headers(init?.headers).get('Range') ?? '');
  if (!range) throw new Error('Expected a bounded byte range');
  const bytes = Uint8Array.from(atob(COG_BYTES), character => character.charCodeAt(0));
  const start = Number(range[1]);
  const end = Math.min(Number(range[2]), bytes.length - 1);
  if (start > end) {
    return new Response(null, {status: 416, headers: {'Content-Range': `bytes */${bytes.length}`}});
  }
  const data = bytes.slice(start, end + 1);
  return new Response(data, {
    status: 206,
    headers: {
      'Content-Range': `bytes ${start}-${end}/${bytes.length}`,
      'Content-Length': String(data.length),
      'Content-Type': 'image/tiff'
    }
  });
}
