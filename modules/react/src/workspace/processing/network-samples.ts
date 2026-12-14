// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {MapFeature} from '../../map/features';
import type {MapDataset} from '../session';

const SOURCE =
  'Synthetic street and service scenario near Chicago. All routes, names and weights are fictional.';

function position(column: number, row: number) {
  return [-87.658 + column * 0.009, 41.865 + row * 0.006];
}

function createStreets(): MapFeature[] {
  const streets: MapFeature[] = [];
  function connect(column: number, row: number, east: boolean) {
    const bridge = east && column === 2;
    if (bridge && row !== 1 && row !== 4) return;
    const closed = Number(bridge && row === 1);
    const minutes = bridge ? 2 : east ? 1.5 : 1;
    const oneWay = !east && column === 1 ? 1 : 0;
    const name = bridge
      ? closed
        ? 'South bridge'
        : 'North bridge'
      : east
        ? 'Street ' + (row + 1)
        : 'Avenue ' + (column + 1);
    streets.push({
      type: 'Feature',
      geometry: {
        type: 'LineString',
        coordinates: [position(column, row), position(column + Number(east), row + Number(!east))]
      },
      properties: {closed, minutes, oneWay, name}
    });
  }
  for (let row = 0; row < 6; row++) {
    for (let column = 0; column < 6; column++) {
      if (column < 5) connect(column, row, true);
      if (row < 5) connect(column, row, false);
    }
  }
  return streets;
}

export const networkSamples: MapDataset[] = [
  {
    name: 'Bridge district · Streets',
    source: SOURCE,
    features: createStreets(),
    style: {field: 'closed', palette: 'Ember', size: 3, classes: 2, method: 'equal'}
  },
  {
    name: 'Clinics',
    source: SOURCE,
    style: {field: '', color: '#12947c', size: 10},
    features: [
      {
        type: 'Feature',
        geometry: {type: 'Point', coordinates: position(1, 1)},
        properties: {name: 'Elm Clinic', capacity: 100}
      },
      {
        type: 'Feature',
        geometry: {type: 'Point', coordinates: position(4, 5)},
        properties: {name: 'Lake Clinic', capacity: 70}
      }
    ]
  },
  {
    name: 'Households',
    source: SOURCE,
    style: {field: 'residents', size: 6, palette: 'Ocean'},
    features: [3, 5, 0, 2, 4].flatMap(column =>
      [1, 0, 3, 4].map(row => ({
        type: 'Feature' as const,
        geometry: {type: 'Point' as const, coordinates: position(column, row + 0.15)},
        properties: {
          name: 'Block ' + (column + 1) + '-' + (row + 1),
          residents: 20 + ((column * 19 + row * 7) % 80)
        }
      }))
    )
  }
];
