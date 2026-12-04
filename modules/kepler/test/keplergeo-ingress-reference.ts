// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {CatalogFeature, CatalogFeatureCollection} from '../src/analysis/catalog-geojson';

export const INGRESS_FEATURES = {
  type: 'FeatureCollection',
  features: [
    {
      type: 'Feature',
      id: 0,
      properties: {nested: {labels: ['001', null]}},
      geometry: {
        type: 'MultiPolygon',
        coordinates: [
          [
            [
              [0, 0],
              [8, 0],
              [8, 6],
              [0, 6],
              [0, 0]
            ],
            [
              [2, 2],
              [2, 4],
              [4, 4],
              [4, 2],
              [2, 2]
            ]
          ],
          [
            [
              [10, 0],
              [14, 0],
              [10, 3],
              [10, 0]
            ]
          ]
        ]
      }
    },
    {type: 'Feature', id: 'null-row', properties: null, geometry: null},
    {
      type: 'Feature',
      id: '004',
      properties: {},
      geometry: {
        type: 'MultiLineString',
        coordinates: [
          [
            [-3, 0],
            [0, 4]
          ],
          [
            [10, 10],
            [10, 12],
            [7, 12]
          ]
        ]
      }
    },
    {type: 'Feature', id: null, properties: {}, geometry: {type: 'MultiPoint', coordinates: []}},
    {
      type: 'Feature',
      properties: {},
      geometry: {
        type: 'Polygon',
        coordinates: [
          [
            [-3, 0],
            [0, 0],
            [0, 4],
            [-3, 0]
          ]
        ]
      }
    },
    {
      type: 'Feature',
      id: 'points',
      properties: {weight: 3},
      geometry: {
        type: 'MultiPoint',
        coordinates: [
          [-3, 0, 12],
          [5, -2, 4]
        ]
      }
    }
  ]
} satisfies CatalogFeatureCollection & {features: (CatalogFeature & {type: 'Feature'})[]};

// Rectangle 8×6 less the 2×2 hole, plus a 3–4–5 triangle. The last polygon is a
// second 3–4–5 triangle. Both line parts have length 5 with no edge between parts.
export const INGRESS_MEASURES = {
  source_index: [0, 1, 2, 3, 4, 5],
  source_id: ['0', 'null-row', '004', null, null, 'points'],
  geometry_type: ['MultiPolygon', null, 'MultiLineString', 'MultiPoint', 'Polygon', 'MultiPoint'],
  area: [50, null, null, null, 6, null],
  length: [48, null, 10, null, 12, null],
  vertex_count: [14, 0, 5, 0, 4, 2],
  minimum_x: [0, null, -3, null, -3, -3],
  maximum_x: [14, null, 10, null, 0, 5],
  minimum_y: [0, null, 0, null, 0, -2],
  maximum_y: [6, null, 12, null, 4, 0]
};
