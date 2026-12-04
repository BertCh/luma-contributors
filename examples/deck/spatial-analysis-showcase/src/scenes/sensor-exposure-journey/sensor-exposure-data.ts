// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUSpatialContext,
  GPUTemporalContext
} from '@luma-contributors/analysis/analysis-core';
import type {GPUSpaceTimeKrigingSettings} from '@luma-contributors/analysis/gpu-spatial-analysis';

export const SENSOR_EXPOSURE_ID = 'sensor-exposure-journey';

const TIME_ORIGIN = 4294967294n;
const CELL_SIZE = 100;
const WIDTH = 8;
const HEIGHT = 2;

export const SENSOR_EXPOSURE_MODEL = {
  covariance: {
    type: 'separable',
    spatial: {model: 'spherical', nugget: 0, sill: 1, range: 400},
    temporal: {model: 'spherical', nugget: 0, sill: 1, range: 4},
    sill: 4
  },
  mean: 10,
  searchAnisotropy: 100,
  searchRadius: 250
} as const satisfies GPUSpaceTimeKrigingSettings;

const ZONE_NAMES = ['West', 'East', 'Fringe', 'Outer'] as const;
const CELL_POPULATION = [10, 70, 20, 5, 90, 10, 30, 80, 5, 0, 15, 80, 10, 45, 20, 120];

export type SensorExposureCell = {
  zone: number;
  population: number;
  center: [number, number];
  polygon: [number, number][];
};

export type SensorExposureLayer = 'prediction' | 'zone-mean';

export function createSensorExposureFixture() {
  const spatialContext: GPUSpatialContext = {
    coordinateSpace: 'planar',
    metric: 'native',
    units: 'meters',
    frame: {
      id: 'sensor-exposure-planar-meters',
      kind: 'crs',
      origin: [0, 0],
      axisOrder: 'enu',
      unit: {name: 'meter', metersPerUnit: 1}
    }
  };
  const temporalContext: GPUTemporalContext = {
    encoding: 'int64-words',
    unit: 'second',
    epoch: 'unix',
    timeZone: 'UTC',
    axis: {kind: 'irregular'}
  };

  // Row order interleaves the two fixed stations. Station 0's accepted measurements
  // occupy the same period but occur three seconds apart.
  const observations = [
    {station: 1, time: TIME_ORIGIN + 4n, value: 30, mask: 1},
    {station: 0, time: TIME_ORIGIN + 3n, value: 22, mask: 1},
    {station: 0, time: TIME_ORIGIN + 2n, value: 900, mask: 0},
    {station: 1, time: TIME_ORIGIN + 1n, value: 18, mask: 1},
    {station: 0, time: TIME_ORIGIN, value: 14, mask: 1},
    {station: 2, time: TIME_ORIGIN + 1n, value: 800, mask: 1}
  ];
  const stationPositions: [number, number][] = [
    [50, 50],
    [450, 50]
  ];
  const cells: SensorExposureCell[] = CELL_POPULATION.map((population, index) => {
    const column = index % WIDTH;
    const row = Math.floor(index / WIDTH);
    const west = column * CELL_SIZE;
    const south = row * CELL_SIZE;
    const east = west + CELL_SIZE;
    const north = south + CELL_SIZE;
    const zone = column < 3 ? 0 : column < 6 ? 1 : row === 1 && column === 7 ? 3 : 2;
    return {
      zone,
      population,
      center: [(west + east) / 2, (south + north) / 2],
      polygon: [
        [west, south],
        [east, south],
        [east, north],
        [west, north]
      ]
    };
  });

  return {
    spatialContext,
    temporalContext,
    periodAxis: {kind: 'fixed' as const, origin: TIME_ORIGIN, width: 4n, count: 2},
    predictionTime: TIME_ORIGIN + 2n,
    stationPositions,
    observations,
    grid: {width: WIDTH, height: HEIGHT, cellSize: CELL_SIZE},
    cells,
    zoneNames: ZONE_NAMES
  };
}
