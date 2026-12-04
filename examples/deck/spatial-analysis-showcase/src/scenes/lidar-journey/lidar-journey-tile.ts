// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {LASWriter} from '@loaders.gl/pointclouds/las/bundled';
import {LocalMetricProjection} from '../../engine/projection';
import {KING_COUNTY_ORIGIN, loadLidarJourneyLAS} from './lidar-journey-input';

const TILE_ORIGIN: [number, number, number] = [800_000, 4_500_000, 100];

/** Original LAS 1.2 tile with flat ground, one isolated crown, and two sloped roof patches. */
export function makeTinyLidarJourneyTile(): ArrayBuffer {
  const positions: number[] = [];
  const classifications: number[] = [];
  const returnNumbers: number[] = [];
  const add = (
    east: number,
    north: number,
    elevation: number,
    classification: number,
    returnNumber = 1
  ) => {
    positions.push(east + TILE_ORIGIN[0], north + TILE_ORIGIN[1], elevation + TILE_ORIGIN[2]);
    classifications.push(classification);
    returnNumbers.push(returnNumber);
  };
  for (let row = 0; row < 9; row++) {
    for (let column = 0; column < 12; column++) add(column + 0.5, row + 0.5, 0, 2);
  }
  // Rows 108–113. Noise precedes the roofs so a post-filter row index cannot stand in for a source ID.
  add(5.25, 6.25, 2, 5, 2);
  add(5.25, 6.5, 4, 5, 1);
  add(5.75, 6.75, 8, 5, 3);
  add(5.5, 6.5, 20, 7);
  add(0.5, 0.5, 12, 5);
  add(2.75, 6.5, 0.25, 1, 2);
  for (let row = 0; row < 3; row++) {
    for (let column = 0; column < 3; column++) add(2.25 + column, 2.25 + row, 6 + column / 2, 6);
  }
  add(4.75, 4.75, 13, 6);
  for (let row = 0; row < 3; row++) {
    for (let column = 0; column < 3; column++) add(7.25 + column, 2.25 + row, 8 - column / 4, 6);
  }
  return LASWriter.encodeSync(
    {
      schema: {fields: [], metadata: {}},
      topology: 'point-list',
      mode: 0,
      attributes: {
        POSITION: {value: Float64Array.from(positions), size: 3},
        classification: {value: Uint8Array.from(classifications), size: 1},
        returnNumber: {value: Uint8Array.from(returnNumbers), size: 1},
        numberOfReturns: {value: Uint8Array.from(returnNumbers, () => 3), size: 1}
      }
    },
    {
      las: {
        version: '1.2',
        pointDataRecordFormat: 0,
        scale: [1 / 128, 1 / 128, 1 / 128],
        offset: TILE_ORIGIN
      }
    }
  );
}

/** Place the invented tile near the map centre when shown in synthetic-data mode. */
export function loadTinyLidarJourneyTile() {
  const projection = new LocalMetricProjection(KING_COUNTY_ORIGIN);
  return loadLidarJourneyLAS(makeTinyLidarJourneyTile(), {
    sourceId: 'lidar-journey:original-las',
    grid: {origin: [0, 0], cellSize: 1, width: 12, height: 9},
    roofWindows: [
      {id: 'west-roof', bounds: [2, 2, 5, 5], classification: 6},
      {id: 'east-roof', bounds: [7, 2, 10, 5], classification: 6},
      {id: 'empty-window', bounds: [7, 5, 10, 8], classification: 6}
    ],
    las: {
      origin: TILE_ORIGIN,
      spatialContext: {
        coordinateSpace: 'planar',
        metric: 'native',
        units: 'meters',
        axisMetersPerUnit: [1, 1, 1]
      }
    },
    projectToLongitudeLatitude: (east, north) => projection.unproject(east, north)
  });
}
