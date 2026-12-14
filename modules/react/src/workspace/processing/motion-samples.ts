// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {MapFeature} from '../../map/features';
import type {MapDataset} from '../session';

const source = 'Synthetic observations near Boston Harbor for exploring the tools.';
const harborCells = [
  '892a30661d7ffff',
  '892a30661d3ffff',
  '892a30661c3ffff',
  '892a30661c7ffff',
  '892a306618bffff',
  '892a306619bffff',
  '892a306656fffff'
];

function makeFleet(): MapFeature[] {
  const fixes: MapFeature[] = [];
  for (let route = 0; route < 6; route++) {
    const track = 'Launch ' + (route + 1);
    for (let minute = 0; minute < 40; minute++) {
      // Each vessel pauses at two berths. One observation is displaced and one track has a gap.
      const progress = Math.min(1, Math.max(0, (minute - 9) / 19));
      const east = route % 2 ? 1 - progress : progress;
      const longitude = -71.051 + east * 0.009 + Math.sin(minute + route) * 0.00004;
      const latitude =
        42.357 +
        route * 0.00055 +
        Math.sin(progress * Math.PI) * (route - 2) * 0.0005 +
        (route === 0 && minute === 16 ? -0.004 : 0);
      const time = new Date(
        Date.UTC(2026, 4, 10, 8, minute + (route === 2 && minute >= 20 ? 40 : 0))
      );
      fixes.push({
        type: 'Feature',
        geometry: {type: 'Point', coordinates: [longitude, latitude]},
        properties: {
          Track: track,
          Time: time.toISOString(),
          name: track + ' · ' + time.toISOString().slice(11, 16),
          Flow: 1 + ((route + minute) % 6),
          Origin: minute % 2 ? harborCells[0] : harborCells[route + 1],
          Destination: minute % 2 ? harborCells[route + 1] : harborCells[0]
        }
      });
    }
  }
  return fixes;
}

function makeZone(name: string, west: number): MapFeature {
  return {
    type: 'Feature',
    properties: {name},
    geometry: {
      type: 'Polygon',
      coordinates: [
        [
          [west, 42.3566],
          [west + 0.0016, 42.3566],
          [west + 0.0016, 42.3602],
          [west, 42.3602],
          [west, 42.3566]
        ]
      ]
    }
  };
}

function makeCloud(): MapFeature[] {
  const points: MapFeature[] = [];
  for (let column = 0; column < 28; column++) {
    for (let row = 0; row < 20; row++) {
      const longitude = -71.066 + column * 0.00024;
      const latitude = 42.354 + row * 0.00018;
      const terrain = 4 + row * 0.3 + 2 * Math.sin(column / 6);
      const canopy = Math.max(
        0,
        16 - Math.hypot(column - 10, row - 7) * 2,
        12 - Math.hypot(column - 19, row - 12) * 2.2
      );
      for (const height of canopy ? [0, canopy] : [0]) {
        const elevation = Number((terrain + height).toFixed(2));
        points.push({
          type: 'Feature',
          geometry: {type: 'Point', coordinates: [longitude, latitude, elevation]},
          properties: {Elevation: elevation, Classification: height ? 5 : 2}
        });
      }
    }
  }
  return points;
}

export const motionSamples: MapDataset[] = [
  {
    name: 'Harbor fleet',
    features: makeFleet(),
    style: {field: 'Flow', palette: 'Viridis', size: 4},
    source: source + ' H3 fields describe a separate example of passenger transfers.'
  },
  {
    name: 'Harbor zones',
    features: [makeZone('West berth', -71.0518), makeZone('East berth', -71.0428)],
    style: {field: '', opacity: 0.35},
    source
  },
  {
    name: 'Canopy returns',
    features: makeCloud(),
    style: {field: 'Elevation', palette: 'Viridis'},
    source: source + ' Elevations in meters. Class 2 is ground and class 5 is vegetation.'
  }
];
