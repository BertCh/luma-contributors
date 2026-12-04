// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  computeMapMatchingOnCPU,
  getGPUMapMatchingParameterValues
} from '@luma-contributors/analysis/gpu-network';
import type {CatalogFeatureCollection, CatalogPosition} from '../src/analysis/catalog-geojson';
import type {CatalogNetworkParameters, SnappedPoint} from '../src/analysis/catalog-network';

export const SNAP_DISTANCE = 2;
export const SNAP_NETWORK_PARAMETERS: CatalogNetworkParameters = {
  coordinateSystem: 'planar',
  snapTolerance: 0,
  splitAtSharedVertices: true,
  costMode: 'length',
  forwardCostProperty: '',
  reverseCostProperty: '',
  onewayProperty: ''
};

export const SNAP_LINES: CatalogFeatureCollection = {
  type: 'FeatureCollection',
  features: [
    {
      id: 'z-bend',
      geometry: {
        type: 'LineString',
        coordinates: [
          [0, 0],
          [8, 0],
          [8, 6]
        ]
      },
      properties: {}
    },
    {
      id: 'a-parallel',
      geometry: {
        type: 'LineString',
        coordinates: [
          [0, 4],
          [6, 4]
        ]
      },
      properties: {}
    }
  ]
};

export const SNAP_POINTS: readonly CatalogPosition[] = [
  [3, 2],
  [10, 3],
  [3, -3],
  [6, 2],
  [4, 4]
];

// [3, 2] ties across edges, [6, 2] ties across segments of the same edge as well.
// On the second leg, [8, 3] is 8 + 3 units along a 14-unit edge. The parallel road is 6 units.
export const EXPECTED_SNAPS: readonly (SnappedPoint | null)[] = [
  {edge: 0, fraction: 3 / 14, distance: 2, position: [3, 0]},
  {edge: 0, fraction: 11 / 14, distance: 2, position: [8, 3]},
  null,
  {edge: 0, fraction: 6 / 14, distance: 2, position: [6, 0]},
  {edge: 1, fraction: 4 / 6, distance: 0, position: [4, 4]}
];

export const ANTIMERIDIAN_INPUTS: Record<string, CatalogFeatureCollection> = {
  lines: {
    type: 'FeatureCollection',
    features: [
      {
        id: 'date-line',
        geometry: {
          type: 'LineString',
          coordinates: [
            [179, 0],
            [-179, 0]
          ]
        }
      }
    ]
  },
  points: {
    type: 'FeatureCollection',
    features: [{id: 'midpoint', geometry: {type: 'Point', coordinates: [180, 0]}}]
  }
};

export const LENGTH_49_ROAD: CatalogFeatureCollection['features'][number] = {
  id: 'first-road',
  geometry: {
    type: 'LineString',
    coordinates: [
      [0, 0],
      [49, 0]
    ]
  }
};

export const LENGTH_49_FIRST_FIX: CatalogFeatureCollection['features'][number] = {
  id: 'first-fix',
  geometry: {type: 'Point', coordinates: [1, 0]}
};

export function makeLength49SnapInputs(
  includeReverse: boolean
): Record<string, CatalogFeatureCollection> {
  const features = [LENGTH_49_ROAD];
  if (includeReverse)
    features.push({
      id: 'reverse-road',
      geometry: {
        type: 'LineString',
        coordinates: [
          [49, 0],
          [0, 0]
        ]
      }
    });
  return {
    lines: {type: 'FeatureCollection', features},
    points: {type: 'FeatureCollection', features: [LENGTH_49_FIRST_FIX]}
  };
}

export function makeSnapInputs(includeInvalidRow: boolean) {
  const points: CatalogFeatureCollection = {
    type: 'FeatureCollection',
    features: [
      {
        id: 'multipoint',
        geometry: {
          type: 'MultiPoint',
          coordinates: [SNAP_POINTS[0], ...(includeInvalidRow ? [[NaN, 2]] : []), SNAP_POINTS[1]]
        },
        properties: {}
      },
      {id: 19, geometry: {type: 'Point', coordinates: SNAP_POINTS[2]}, properties: {}},
      {id: 'corner-tie', geometry: {type: 'Point', coordinates: SNAP_POINTS[3]}, properties: {}},
      {id: 'parallel', geometry: {type: 'Point', coordinates: SNAP_POINTS[4]}, properties: {}}
    ]
  };
  return {lines: SNAP_LINES, points};
}

/** The independently packed operation inputs have three disconnected edges and five tracks. */
export function computeDirectSnapTwin() {
  return computeMapMatchingOnCPU(
    {
      positions: Float32Array.of(3, 2, 10, 3, 3, -3, 6, 2, 4, 4),
      trackOffsets: Uint32Array.of(0, 1, 2, 3, 4, 5),
      parameters: getGPUMapMatchingParameterValues({sigma: 2, beta: 1, searchRadius: 2}),
      topology: {
        offsets: Uint32Array.of(0, 1, 1, 2, 2, 3, 3),
        neighbors: Uint32Array.of(1, 3, 5),
        nodePositions: Float32Array.of(0, 0, 8, 0, 8, 0, 8, 6, 0, 4, 6, 4)
      }
    },
    {cellSize: 2, candidateCount: 1}
  );
}
