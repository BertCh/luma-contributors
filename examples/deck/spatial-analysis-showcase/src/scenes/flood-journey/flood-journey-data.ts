// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateRequirement} from '@luma-contributors/analysis/analysis-core';
import {makeGPURasterMetadata} from '@luma-contributors/analysis/raster-analysis';
import fixture from './flood-journey-fixture.json';

export const FLOOD_JOURNEY_ID = 'flood-journey';
export const FLOOD_FIXTURE = fixture;
export const FLOOD_GRID = makeGPURasterMetadata({
  width: fixture.elevation[0].length,
  height: fixture.elevation.length,
  cellSize: fixture.cellSize,
  origin: [0, fixture.elevation.length * fixture.cellSize]
});
export const FLOOD_CELL_COUNT = FLOOD_GRID.width * FLOOD_GRID.height;

/** All assets are straight segments or rectangular footprints on the fixed north-up grid. */
export function validateFloodAssetCoverage(positions: readonly (readonly number[])[]) {
  const east = FLOOD_GRID.width * fixture.cellSize;
  const north = FLOOD_GRID.height * fixture.cellSize;
  validateRequirement(
    FLOOD_JOURNEY_ID,
    positions.every(([x, y]) => x >= 0 && x <= east && y >= 0 && y <= north),
    `asset positions must lie within the assessed grid [0, ${east}] × [0, ${north}] meters`
  );
}

export function createFloodJourneyInputs() {
  validateFloodAssetCoverage([
    ...fixture.nodes,
    ...fixture.buildings.flatMap(({bounds}) => getBuildingRing(bounds))
  ]);
  const elevation = Float32Array.from(fixture.elevation.flat());
  const rainfall = new Float32Array(FLOOD_CELL_COUNT);
  const flowDirections = new Uint32Array(FLOOD_CELL_COUNT);
  const streams = new Uint32Array(FLOOD_CELL_COUNT);
  const barrierMask = new Uint32Array(FLOOD_CELL_COUNT);
  const ditchColumn = FLOOD_GRID.width - 1;
  for (let cell = 0; cell < FLOOD_CELL_COUNT; cell++) {
    const column = cell % FLOOD_GRID.width;
    const row = Math.floor(cell / FLOOD_GRID.width);
    if (fixture.rainColumns.includes(column)) {
      if (row >= fixture.rainStartRow) {
        rainfall[cell] = fixture.rainfallRate;
        streams[cell] = 1;
      } else {
        flowDirections[cell] = 4; // The dry northern crest drains south to the channel.
      }
    } else if (column === fixture.leveeColumn) {
      barrierMask[cell] = 1;
      flowDirections[cell] = 16; // The levee has a known drainage reference to its west.
    } else if (column === ditchColumn) {
      if (row === fixture.ditchOutletRow) streams[cell] = 1;
      else flowDirections[cell] = row < fixture.ditchOutletRow ? 4 : 64;
    } else {
      flowDirections[cell] = 1; // ESRI D8 east, within the same side of the levee.
    }
  }
  const offsets = new Uint32Array(fixture.nodes.length + 1);
  for (const road of fixture.roads) offsets[road.from + 1]++;
  for (let node = 0; node < fixture.nodes.length; node++) offsets[node + 1] += offsets[node];
  // The fixture's directed roads are in CSR source order. Each line row is also its edge slot.
  const topology = {
    offsets,
    neighbors: Uint32Array.from(fixture.roads, road => road.to),
    weights: Float32Array.from(fixture.roads, road => road.minutes)
  };
  return {elevation, rainfall, flowDirections, streams, barrierMask, topology};
}

export function getBuildingRing(bounds: readonly number[]): [number, number][] {
  const [west, south, east, north] = bounds;
  return [
    [west, south],
    [east, south],
    [east, north],
    [west, north]
  ];
}
