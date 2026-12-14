// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Polygon} from 'geojson';
import {assignGridCell, type MapFeature} from '../../map/features';
import {MAX_LATITUDE, type Bounds, type Coordinate} from '../../map/projection';
import {interpolate} from '../../statistics/numeric';
import type {MapDataset, MapLayer} from '../session';
import {publishGridPrecision} from './gpu/gr-1-precision';
import {resolveTimeColumn} from './motion-time';
import type {ToolRun} from './types';

export type Observation = {point: Coordinate; row: number; value: number; time: number};
export type PointGrid = {bounds: Bounds; width: number; height: number; size: number};

export function collectObservations(
  layer: MapLayer,
  rows: readonly number[],
  {field, time, gpu = false}: {field?: string; time?: string; gpu?: boolean} = {}
) {
  const column = field ? layer.columns.find(item => item.key === field) : undefined;
  const timeSelection = time === undefined ? undefined : resolveTimeColumn(layer, rows, time);
  if (field && !column) throw new Error('Select a numeric field in ' + layer.name + '.');
  if (time !== undefined && !timeSelection) throw new Error('Choose a date or numeric time field.');
  const observations: Observation[] = [];
  const limit = gpu ? 25000 : 100000;
  const round = gpu ? Math.fround : (value: number) => value;
  let skipped = 0;
  for (const row of rows) {
    const geometry = layer.features[row].geometry;
    if (geometry.type !== 'Point' && geometry.type !== 'MultiPoint')
      throw new Error('Choose only points or multipoints.');
    const locations = geometry.type === 'Point' ? [geometry.coordinates] : geometry.coordinates;
    const value = round(column ? column.values[row] : 1);
    const timestamp = timeSelection ? timeSelection.column.values[row] : 0;
    if (!Number.isFinite(value) || !Number.isFinite(timestamp)) {
      skipped += locations.length;
      continue;
    }
    if (observations.length + locations.length > limit)
      throw new Error('Filter to ' + limit.toLocaleString() + ' usable locations or fewer.');
    for (const [longitude, latitude] of locations) {
      if (!(Math.abs(latitude) <= MAX_LATITUDE && Math.abs(longitude) <= 180))
        throw new Error('Choose points within the Web Mercator map.');
      observations.push({point: [round(longitude), round(latitude)], row, value, time: timestamp});
    }
  }
  if (!observations.length) throw new Error('No usable observations in ' + layer.name + '.');
  return {observations, skipped, representation: timeSelection?.representation};
}

export function createPointGrid(observations: Observation[], resolution: number): PointGrid {
  if (!Number.isInteger(resolution) || resolution < 2 || resolution > 96)
    throw new Error('Choose 2 to 96 cells along the longest side.');
  let west = Infinity;
  let south = Infinity;
  let east = -Infinity;
  let north = -Infinity;
  for (const {
    point: [longitude, latitude]
  } of observations) {
    west = Math.min(west, longitude);
    south = Math.min(south, latitude);
    east = Math.max(east, longitude);
    north = Math.max(north, latitude);
  }
  if (!(west < east && south < north))
    throw new Error('Include locations spanning both longitude and latitude.');
  if (east - west > 180)
    throw new Error('Choose a region spanning at most 180° without crossing the date line.');
  const horizontal = (east - west) * Math.cos(((north + south) * Math.PI) / 360);
  const vertical = north - south;
  const scale = resolution / Math.max(horizontal, vertical);
  const width = Math.max(1, Math.round(horizontal * scale));
  const height = Math.max(1, Math.round(vertical * scale));
  return {bounds: [west, south, east, north], width, height, size: width * height};
}

/** Northern and western edges inclusive. Snap the outer south and east edges inwards. */
export function cellIndex({bounds, width, height}: PointGrid, point: Coordinate) {
  const {row, column} = assignGridCell(point, bounds, width, height);
  return row * width + column;
}

function gridPolygon({bounds, width, height}: PointGrid, index: number): Polygon {
  const {
    bounds: [west, south, east, north]
  } = assignGridCell(index, bounds, width, height);
  return {
    type: 'Polygon',
    coordinates: [
      [
        [west, south],
        [east, south],
        [east, north],
        [west, north],
        [west, south]
      ]
    ]
  };
}

export function cellCenter(
  {bounds: [west, south, east, north], width, height}: PointGrid,
  index: number
): Coordinate {
  return [
    west + (((index % width) + 0.5) * (east - west)) / width,
    north - ((Math.floor(index / width) + 0.5) * (north - south)) / height
  ];
}

export function createTimeBoundaries(start: number, end: number, count: number, isDate: boolean) {
  if (isDate) {
    // Date values are integer milliseconds, but their difference can exceed the safe integer range.
    const origin = BigInt(start);
    const span = BigInt(end) - origin;
    const periods = BigInt(count);
    return Array.from({length: count + 1}, (_, index) =>
      Number(origin + (span * BigInt(index) + periods - 1n) / periods)
    );
  }
  return Array.from({length: count + 1}, (_, index) => {
    if (index === 0) return start;
    if (index === count) return end;
    const offset = ((end - start) * index) / count;
    return Number.isFinite(offset) ? start + offset : interpolate(start, end, index / count);
  });
}

/** Find the last period that has started. The final boundary belongs to the final period. */
export function findTimePeriod(timestamp: number, boundaries: readonly number[]) {
  let first = 0;
  let last = boundaries.length - 1;
  while (last - first > 1) {
    const middle = Math.floor((first + last) / 2);
    if (timestamp >= boundaries[middle]) first = middle;
    else last = middle;
  }
  return first;
}

export function getPeriodMidpoint(start: number, end: number, isDate: boolean) {
  // Carry the half milliseconds separately so the ceiling stays exact near Date's limits.
  return isDate
    ? Math.floor(start / 2) + Math.floor(end / 2) + Number(start % 2 !== 0 || end % 2 !== 0)
    : start / 2 + end / 2;
}

export function gridResult(
  grid: PointGrid,
  run: ToolRun,
  name: string,
  field: string,
  details: string,
  properties: (index: number) => Record<string, number | string | null>,
  diverging = false,
  float32Bands?: readonly string[]
): MapDataset {
  run.signal.throwIfAborted();
  const {width, height} = grid;
  const features = Array.from(
    {length: grid.size},
    (_, index): MapFeature => ({
      type: 'Feature',
      id: index,
      geometry: gridPolygon(grid, index),
      properties: {
        name: 'Cell ' + (Math.floor(index / width) + 1) + ', ' + ((index % width) + 1),
        ...properties(index)
      }
    })
  );
  const dataset: MapDataset = {
    name: name + ' · ' + run.layer.name,
    features,
    style: {
      field,
      palette: diverging ? 'Diverging' : 'Viridis',
      method: diverging ? 'symmetric' : 'quantile',
      outline: false,
      opacity: 0.92
    },
    source: [details, width + ' × ' + height + ' cells in longitude/latitude', run.layer.source]
      .filter(Boolean)
      .join(' · ')
  };
  if (!float32Bands) return dataset;
  const [west, south, east, north] = grid.bounds;
  const spacing: Coordinate = [(east - west) / width, (north - south) / height];
  const firstCenter: Coordinate = [west + spacing[0] / 2, north - spacing[1] / 2];
  return publishGridPrecision(
    dataset,
    {width, height, spacing, firstCenter, float32Bands: []},
    [],
    float32Bands
  );
}

export async function yieldPointWork(run: ToolRun, progress: number, message: string) {
  run.progress?.(progress, message);
  await new Promise<void>(resolve => setTimeout(resolve, 0));
  run.signal.throwIfAborted();
}
