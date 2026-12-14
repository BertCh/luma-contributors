// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {InterpolationSetup} from '@luma-contributors/react/interpolation';
import {
  unproject,
  type Bounds,
  type Coordinate,
  type MapFeature
} from '@luma-contributors/react/map';

export const MAXIMUM_SAMPLES = 25_000;
const MAXIMUM_LATITUDE = unproject([0, 0])[1];

export type Samples = {positions: Float32Array; values: Float32Array};
type PointLocations = Coordinate[] | 'geometry' | 'extent' | 'capacity';
type PointRows = {
  features: readonly MapFeature[];
  rows: readonly number[];
  locations: Map<number, PointLocations>;
};

export function preparePointRows(
  features: readonly MapFeature[],
  rows: readonly number[]
): PointRows {
  return {features, rows, locations: new Map()};
}

function packLocations({geometry}: MapFeature): PointLocations {
  if (geometry.type !== 'Point' && geometry.type !== 'MultiPoint') return 'geometry';
  const locations = geometry.type === 'Point' ? [geometry.coordinates] : geometry.coordinates;
  if (locations.length > MAXIMUM_SAMPLES) return 'capacity';
  const points: Coordinate[] = [];
  for (const [longitude, latitude] of locations) {
    // Check source coordinates against the map extent before packing to GPU precision.
    if (!(Math.abs(longitude) <= 180 && Math.abs(latitude) <= MAXIMUM_LATITUDE)) return 'extent';
    points.push([Math.fround(longitude), Math.fround(latitude)]);
  }
  return points;
}

export function inspectSamples({features, rows, locations}: PointRows, source: readonly number[]) {
  let count = 0;
  let west = Infinity;
  let south = Infinity;
  let east = -Infinity;
  let north = -Infinity;
  let missing = 0;
  let overflow = 0;
  let rounded = 0;
  let issue = '';
  for (const row of rows) {
    const original = source[row];
    if (!Number.isFinite(original)) {
      missing++;
      continue;
    }
    const value = Math.fround(original);
    if (!Number.isFinite(value)) {
      overflow++;
      continue;
    }
    let points = locations.get(row);
    if (points === undefined) {
      points = packLocations(features[row]);
      locations.set(row, points);
    }
    if (points === 'geometry' || points === 'extent') {
      issue =
        points === 'geometry'
          ? 'Choose a point layer.'
          : 'Use coordinates inside the Web Mercator map.';
      break;
    }
    if (points === 'capacity' || count + points.length > MAXIMUM_SAMPLES) {
      issue = 'Filter down to 25,000 sample locations or fewer.';
      break;
    }
    if (points.length && value !== original) rounded++;
    for (const [longitude, latitude] of points) {
      west = Math.min(west, longitude);
      south = Math.min(south, latitude);
      east = Math.max(east, longitude);
      north = Math.max(north, latitude);
    }
    count += points.length;
  }
  if (!issue && count < 2) {
    issue = `${count} sample ${count === 1 ? 'location' : 'locations'}. Include at least two with finite float32 values.`;
  }
  if (!issue && !(east > west && north > south)) {
    issue = 'Select observations spanning both longitude and latitude.';
  }
  if (!issue && east - west > 180) {
    issue = 'Filter to one region spanning at most 180° of longitude.';
  }
  const bounds: Bounds | undefined = issue ? undefined : [west, south, east, north];
  return {issue, count, bounds, missing, overflow, rounded};
}

export function packSamples(
  {rows, locations}: PointRows,
  source: readonly number[],
  count: number
): Samples {
  const positions = new Float32Array(count * 2);
  const values = new Float32Array(count);
  let index = 0;
  for (const row of rows) {
    const points = locations.get(row);
    if (!points || typeof points === 'string') continue;
    const value = Math.fround(source[row]);
    if (!Number.isFinite(value)) continue;
    for (const [longitude, latitude] of points) {
      positions[index * 2] = longitude;
      positions[index * 2 + 1] = latitude;
      values[index++] = value;
    }
  }
  return {positions, values};
}

export function describeGrid(
  bounds: Bounds,
  sampleCount: number,
  resolution: number
): InterpolationSetup {
  const [west, south, east, north] = bounds;
  const horizontal = (east - west) * Math.cos(((north + south) * Math.PI) / 360);
  const vertical = north - south;
  const scale = resolution / Math.max(horizontal, vertical);
  return {
    width: Math.max(1, Math.round(horizontal * scale)),
    height: Math.max(1, Math.round(vertical * scale)),
    sampleCount,
    bounds,
    geographic: true
  };
}

export function hasDistinctCenters({width, height, bounds}: InterpolationSetup) {
  function axisHasDistinctCenters(minimum: number, maximum: number, count: number) {
    // Match the float32 subtraction, division, multiplication and addition used by GPU IDW.
    const step = Math.fround(Math.fround(maximum - minimum) / count);
    let previous = -Infinity;
    for (let index = 0; index < count; index++) {
      const center = Math.fround(minimum + Math.fround((index + 0.5) * step));
      if (center <= previous) return false;
      previous = center;
    }
    return true;
  }
  const [west, south, east, north] = bounds;
  return axisHasDistinctCenters(west, east, width) && axisHasDistinctCenters(south, north, height);
}
