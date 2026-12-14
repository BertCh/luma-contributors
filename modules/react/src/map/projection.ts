// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {MapFeature} from './features';

export type Coordinate = [number, number];
export type Bounds = [number, number, number, number];
export type MapCamera = {longitude: number; latitude: number; zoom: number};
export type MapSize = {width: number; height: number};
const RADIANS = Math.PI / 180;
const EARTH_RADIUS = 6371008.8;
export const EARTH_CIRCUMFERENCE_METERS = 2 * Math.PI * EARTH_RADIUS;
export const MAX_LATITUDE = 85.0511287798066;

/** Local ground distance along a parallel, even when the bar spans most of a world. */
export function getScaleBar(camera: MapCamera, maximumWidth = 100) {
  const latitude = Math.min(MAX_LATITUDE, Math.abs(camera.latitude));
  const resolution =
    (EARTH_CIRCUMFERENCE_METERS * Math.cos(latitude * RADIANS)) / (256 * 2 ** camera.zoom);
  const limit = maximumWidth * resolution;
  const magnitude = 10 ** Math.floor(Math.log10(limit));
  const meters = magnitude * (limit >= 5 * magnitude ? 5 : limit >= 2 * magnitude ? 2 : 1);
  return {meters, width: meters / resolution};
}

export function project([longitude, latitude]: readonly number[]): Coordinate {
  const angle = Math.min(MAX_LATITUDE, Math.max(-MAX_LATITUDE, latitude)) * RADIANS;
  return [(longitude + 180) / 360, (1 - Math.asinh(Math.tan(angle)) / Math.PI) / 2];
}

export function unproject([horizontal, vertical]: Coordinate): Coordinate {
  return [horizontal * 360 - 180, Math.atan(Math.sinh((1 - 2 * vertical) * Math.PI)) / RADIANS];
}

export function fitBounds(
  [west, south, east, north]: Bounds,
  size: MapSize,
  padding = 30
): MapCamera {
  const first = project([west, north]);
  const last = project([east, south]);
  const [longitude, latitude] = unproject([(first[0] + last[0]) / 2, (first[1] + last[1]) / 2]);
  const scale = Math.min(
    Math.max(1, size.width - padding * 2) / Math.max(1e-10, last[0] - first[0]),
    Math.max(1, size.height - padding * 2) / Math.max(1e-10, last[1] - first[1])
  );
  return {longitude, latitude, zoom: Math.max(-2, Math.min(16, Math.log2(scale / 256)))};
}

export function getTransform(camera: MapCamera, size: MapSize) {
  const center = project([camera.longitude, camera.latitude]);
  const scale = 256 * 2 ** camera.zoom;
  const left = size.width / 2 - center[0] * scale;
  const top = size.height / 2 - center[1] * scale;
  function screen(point: readonly number[]): Coordinate {
    const [horizontal, vertical] = project(point);
    return [left + horizontal * scale, top + vertical * scale];
  }
  function world([horizontal, vertical]: Coordinate): Coordinate {
    return unproject([(horizontal - left) / scale, (vertical - top) / scale]);
  }
  function move(from: Coordinate, to: Coordinate, zoom = camera.zoom): MapCamera {
    const level = Math.max(-2, Math.min(22, zoom));
    const factor = 256 * 2 ** level;
    const [longitude, latitude] = unproject([
      (from[0] - left) / scale + (size.width / 2 - to[0]) / factor,
      (from[1] - top) / scale + (size.height / 2 - to[1]) / factor
    ]);
    return {
      zoom: level,
      longitude: Math.min(180, Math.max(-180, longitude)),
      latitude: Math.min(MAX_LATITUDE, Math.max(-MAX_LATITUDE, latitude))
    };
  }
  return {left, top, scale, screen, world, move};
}

export function measureDistance(points: readonly (readonly number[])[]) {
  let length = 0;
  for (let index = 1; index < points.length; index++) {
    length += greatCircleDistance(points[index - 1], points[index]);
  }
  return length;
}

function shortLongitudeDelta(start: number, end: number) {
  const delta = end - start;
  if (delta > 180) return delta - 360;
  if (delta < -180) return delta + 360;
  return delta;
}

export function crossesAntimeridian(path: readonly (readonly number[])[]) {
  return path.some((point, index) => index > 0 && Math.abs(point[0] - path[index - 1][0]) > 180);
}

export function greatCircleDistance(
  [longitude, latitude]: readonly number[],
  [nextLongitude, nextLatitude]: readonly number[]
) {
  const halfLongitude = (shortLongitudeDelta(longitude, nextLongitude) * RADIANS) / 2;
  const halfLatitude = ((nextLatitude - latitude) * RADIANS) / 2;
  const longitudeScale =
    Math.abs(latitude) === 90 || Math.abs(nextLatitude) === 90
      ? 0
      : Math.cos(latitude * RADIANS) * Math.cos(nextLatitude * RADIANS);
  const halfChord = Math.sin(halfLatitude) ** 2 + longitudeScale * Math.sin(halfLongitude) ** 2;
  return 2 * EARTH_RADIUS * Math.asin(Math.sqrt(Math.min(1, halfChord)));
}

/** Spherical area for edges linear in longitude and latitude along the short longitude arc. */
export function measureArea(points: readonly (readonly number[])[]) {
  if (points.length < 3) return 0;
  // Subtract a local reference before summing to retain precision for small footprints.
  const reference = points[0][1];
  const referenceSine = Math.sin(reference * RADIANS);
  let sum = 0;
  let winding = 0;
  points.forEach(([longitude, latitude], index) => {
    const [nextLongitude, nextLatitude] = points[(index + 1) % points.length];
    const delta = shortLongitudeDelta(longitude, nextLongitude);
    winding += delta;
    const midpoint = ((latitude + nextLatitude) / 2) * RADIANS;
    const halfSpan = ((nextLatitude - latitude) * RADIANS) / 2;
    // The edge mean is sin(midpoint) * sinc(halfSpan). Compute each subtraction
    // against the reference without cancellation on small footprints.
    const sineDifference =
      2 *
      Math.cos((midpoint + reference * RADIANS) / 2) *
      Math.sin(((latitude - reference + (nextLatitude - reference)) * RADIANS) / 4);
    const sincDifference =
      Math.abs(halfSpan) < 0.01
        ? halfSpan ** 2 * (-1 / 6 + halfSpan ** 2 * (1 / 120 - halfSpan ** 2 / 5040))
        : Math.sin(halfSpan) / halfSpan - 1;
    sum += delta * RADIANS * (sineDifference + Math.sin(midpoint) * sincDifference);
  });
  // A ring winding around a pole encloses the smaller cap.
  const turns = Math.round(winding / 360);
  if (turns) {
    sum += 2 * Math.PI * turns * referenceSine;
    sum = Math.abs(sum) - 2 * Math.PI;
  }
  return Math.abs(sum) * EARTH_RADIUS ** 2;
}

export function formatMeasurement(value: number, area = false) {
  const unit = area ? 1e6 : 1000;
  return (
    (value >= unit ? value / unit : value).toLocaleString(undefined, {maximumFractionDigits: 2}) +
    ' ' +
    (value >= unit ? 'km' : 'm') +
    (area ? '²' : '')
  );
}

export function orientation(start: Coordinate, end: Coordinate, point: Coordinate) {
  const left = (end[0] - start[0]) * (point[1] - start[1]);
  const right = (end[1] - start[1]) * (point[0] - start[0]);
  const tolerance = 4 * Number.EPSILON * (Math.abs(left) + Math.abs(right));
  return Math.abs(left - right) <= tolerance ? 0 : Math.sign(left - right);
}

/** Even-odd rule with inclusive edges, in the supplied planar coordinate space. */
export function inPolygon(point: Coordinate, ring: readonly Coordinate[]) {
  if (ring.length < 3) return false;
  const [horizontal, vertical] = point;
  let inside = false;
  for (let index = 0, previous = ring.length - 1; index < ring.length; previous = index++) {
    const start = ring[previous];
    const end = ring[index];
    if (vertical < Math.min(start[1], end[1]) || vertical > Math.max(start[1], end[1])) continue;
    const side = orientation(start, end, point);
    if (
      side === 0 &&
      horizontal >= Math.min(start[0], end[0]) &&
      horizontal <= Math.max(start[0], end[0])
    ) {
      return true;
    }
    if (start[1] > vertical !== end[1] > vertical && side > 0 === end[1] > start[1]) {
      inside = !inside;
    }
  }
  return inside;
}

export function getGeometryKind(feature: MapFeature): 'point' | 'polygon' | 'line' {
  const type = feature.geometry.type;
  if (type.endsWith('Point')) return 'point';
  if (type.endsWith('Polygon')) return 'polygon';
  return 'line';
}
