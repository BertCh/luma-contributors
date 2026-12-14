// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getFeatureCenter, type MapFeature} from './features';
import {inPolygon, orientation, type Coordinate} from './projection';

export type MapSelectionMode = 'center' | 'intersects';

// CSS pixels. Projecting a geographic vertex back to the screen can add round-off at high zoom.
const SKETCH_DISTANCE_TOLERANCE = 1e-5;

export function boxRing([left, top]: Coordinate, [right, bottom]: Coordinate): Coordinate[] {
  return [
    [left, top],
    [right, top],
    [right, bottom],
    [left, bottom]
  ];
}

/** Check for non-collinear vertices in the space where the sketch is drawn. */
export function hasArea(
  points: readonly Coordinate[],
  screen?: (position: readonly number[]) => Coordinate
) {
  if (points.length < 3) return false;
  if (!screen) {
    const first = points[0];
    const second = points.find(point => point[0] !== first[0] || point[1] !== first[1]);
    return Boolean(second && points.some(point => orientation(first, second, point) !== 0));
  }
  const displayed = points.map(screen);
  const first = displayed[0];
  let furthest = first;
  let baselineLength = 0;
  for (const point of displayed) {
    const distance = Math.hypot(point[0] - first[0], point[1] - first[1]);
    if (distance > baselineLength) {
      furthest = point;
      baselineLength = distance;
    }
  }
  if (baselineLength <= SKETCH_DISTANCE_TOLERANCE) return false;
  const horizontal = furthest[0] - first[0];
  const vertical = furthest[1] - first[1];
  return displayed.some(
    point =>
      Math.abs(horizontal * (point[1] - first[1]) - vertical * (point[0] - first[0])) >
      baselineLength * SKETCH_DISTANCE_TOLERANCE
  );
}

function isNearSketchPoint(first: Coordinate, second: Coordinate) {
  return Math.hypot(first[0] - second[0], first[1] - second[1]) <= SKETCH_DISTANCE_TOLERANCE;
}

function isNearSketchSegment(point: Coordinate, start: Coordinate, end: Coordinate) {
  const horizontal = end[0] - start[0];
  const vertical = end[1] - start[1];
  const horizontalOffset = point[0] - start[0];
  const verticalOffset = point[1] - start[1];
  const ratio =
    (horizontalOffset * horizontal + verticalOffset * vertical) / (horizontal ** 2 + vertical ** 2);
  const fraction = Math.min(1, Math.max(0, ratio));
  return (
    Math.hypot(horizontalOffset - fraction * horizontal, verticalOffset - fraction * vertical) <=
    SKETCH_DISTANCE_TOLERANCE
  );
}

function crossesEdge(
  start: Coordinate,
  end: Coordinate,
  from: Coordinate,
  to: Coordinate,
  sketch = false
) {
  const tolerance = sketch ? SKETCH_DISTANCE_TOLERANCE : 0;
  for (const axis of [0, 1]) {
    if (
      Math.max(start[axis], end[axis]) + tolerance < Math.min(from[axis], to[axis]) ||
      Math.min(start[axis], end[axis]) > Math.max(from[axis], to[axis]) + tolerance
    ) {
      return false;
    }
  }
  const firstSides = orientation(start, end, from) * orientation(start, end, to);
  const secondSides = orientation(from, to, start) * orientation(from, to, end);
  if (!sketch) return firstSides <= 0 && secondSides <= 0;
  return (
    (firstSides < 0 && secondSides < 0) ||
    isNearSketchSegment(from, start, end) ||
    isNearSketchSegment(to, start, end) ||
    isNearSketchSegment(start, from, to) ||
    isNearSketchSegment(end, from, to)
  );
}

/** Detect crossings, self-touches and retraced edges in a closed screen-space sketch. */
export function hasSelfIntersection(points: readonly Coordinate[]) {
  const ring: Coordinate[] = [];
  for (const point of points) {
    if (!ring.length || !isNearSketchPoint(point, ring[ring.length - 1])) ring.push(point);
  }
  if (ring.length > 1 && isNearSketchPoint(ring[0], ring[ring.length - 1])) ring.pop();
  if (ring.length < 3) return false;
  for (let edge = 0; edge < ring.length; edge++) {
    const start = ring[edge];
    const end = ring[(edge + 1) % ring.length];
    const next = ring[(edge + 2) % ring.length];
    if (isNearSketchSegment(next, start, end) || isNearSketchSegment(start, end, next)) return true;
    for (let other = edge + 2; other < ring.length; other++) {
      if (edge === 0 && other === ring.length - 1) continue;
      if (crossesEdge(start, end, ring[other], ring[(other + 1) % ring.length], true)) return true;
    }
  }
  return false;
}

/** Select original row indices against a screen-space gesture, independent of other filters. */
export function selectMapRows(
  features: readonly MapFeature[],
  ring: readonly Coordinate[],
  screen: (position: readonly number[]) => Coordinate,
  mode: MapSelectionMode = 'center'
): number[] {
  if (!hasArea(ring)) return [];
  let left = Infinity;
  let right = -Infinity;
  let top = Infinity;
  let bottom = -Infinity;
  for (const [horizontal, vertical] of ring) {
    left = Math.min(left, horizontal);
    right = Math.max(right, horizontal);
    top = Math.min(top, vertical);
    bottom = Math.max(bottom, vertical);
  }

  function contains(point: Coordinate) {
    return (
      point[0] >= left &&
      point[0] <= right &&
      point[1] >= top &&
      point[1] <= bottom &&
      inPolygon(point, ring)
    );
  }
  function intersectsLine(points: Coordinate[]) {
    if (contains(points[0])) return true;
    for (let index = 1; index < points.length; index++) {
      const start = points[index - 1];
      const end = points[index];
      if (
        Math.max(start[0], end[0]) < left ||
        Math.min(start[0], end[0]) > right ||
        Math.max(start[1], end[1]) < top ||
        Math.min(start[1], end[1]) > bottom
      )
        continue;
      for (let edge = 0, previous = ring.length - 1; edge < ring.length; previous = edge++) {
        if (crossesEdge(start, end, ring[previous], ring[edge])) return true;
      }
    }
    return false;
  }
  function intersectsPolygon(polygon: number[][][]) {
    let inside = false;
    for (const boundary of polygon) {
      const points = boundary.map(screen);
      if (intersectsLine(points)) return true;
      if (inPolygon(ring[0], points)) inside = !inside;
    }
    return inside;
  }
  function matches(feature: MapFeature) {
    if (mode === 'center') return contains(screen(getFeatureCenter(feature)));
    const {geometry} = feature;
    switch (geometry.type) {
      case 'Point':
        return contains(screen(geometry.coordinates));
      case 'MultiPoint':
        return geometry.coordinates.some(position => contains(screen(position)));
      case 'LineString':
        return intersectsLine(geometry.coordinates.map(screen));
      case 'MultiLineString':
        return geometry.coordinates.some(line => intersectsLine(line.map(screen)));
      case 'Polygon':
        return intersectsPolygon(geometry.coordinates);
      case 'MultiPolygon':
        return geometry.coordinates.some(intersectsPolygon);
    }
  }
  const rows: number[] = [];
  features.forEach((feature, index) => {
    if (matches(feature)) rows.push(index);
  });
  return rows;
}
