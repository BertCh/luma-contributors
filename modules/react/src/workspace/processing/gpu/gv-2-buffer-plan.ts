// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {MapFeature} from '../../../map/features';
import {crossesAntimeridian, greatCircleDistance, type Coordinate} from '../../../map/projection';
import type {ToolRun} from '../types';
import {getFeatureRowIssue, getGeometryCapacityIssue, getGeometryPaths} from './gv-2-limits';

export const BUFFER_RING_VERTICES = 32;
export const BUFFER_QUADRANT_SEGMENTS = 8;
const MAXIMUM_SURFACE_FEATURES = 256;
const MAXIMUM_FRAME_RADIUS_METERS = 1_000_000;

export type BufferSurfaceGeometry = Exclude<
  MapFeature['geometry'],
  GeoJSON.Point | GeoJSON.MultiPoint
>;
type BufferSelection = Pick<ToolRun, 'layer' | 'rows' | 'engine' | 'device'> &
  Partial<Pick<ToolRun, 'values'>>;

export function getPointBufferSizing(pointCount: number) {
  const offsetWords = BUFFER_RING_VERTICES * 2 * pointCount;
  return {
    offsetWords,
    largestBuffer: 4 * offsetWords,
    workingBytes: 12 * offsetWords + 16 * pointCount
  };
}

export function getSurfaceBufferSizing(geometry: BufferSurfaceGeometry) {
  const kind =
    geometry.type === 'LineString' || geometry.type === 'MultiLineString' ? 'lines' : 'polygons';
  const paths = getGeometryPaths(geometry);
  const vertexCount = paths.reduce((count, path) => count + path.length, 0);
  // The round join reserves one row plus two rows per quadrant segment.
  const rowsPerVertex = 1 + 2 * BUFFER_QUADRANT_SEGMENTS;
  const rawVertexCount =
    kind === 'lines'
      ? 2 * rowsPerVertex * vertexCount + (4 * BUFFER_QUADRANT_SEGMENTS - 2) * paths.length
      : (1 + 2 * rowsPerVertex) * vertexCount;
  const rawRingCount = paths.length * (kind === 'lines' ? 1 : 3);
  const expandedRows = rawVertexCount + rawRingCount;
  const intersections = Math.max(256, 2 * expandedRows);
  const boundaryCapacity = 3 * expandedRows + 4 * intersections;
  const ringCapacity = Math.max(16, Math.min(256, Math.floor(boundaryCapacity / 3)));
  const vertexCapacity = boundaryCapacity + ringCapacity;
  const capacity = {intersections, nodedSegments: boundaryCapacity};
  const boundaryRows = expandedRows + intersections;
  // Budget the noder's tables and scans separately from the boundary and ring assembly.
  const workingBytes =
    2 * 1024 ** 2 +
    1536 * boundaryRows +
    384 * boundaryCapacity +
    8 * (vertexCount + vertexCapacity) +
    16 * (rawRingCount + ringCapacity + 2);
  return {
    kind,
    rawVertexCount,
    rawRingCount,
    boundaryRows,
    boundaryCapacity,
    ringCapacity,
    vertexCapacity,
    capacity,
    largestBuffer: 128 * boundaryRows,
    workingBytes
  };
}

export function getBufferSurfaceOrigin(paths: readonly number[][][]): Coordinate {
  let west = Infinity;
  let east = -Infinity;
  let south = Infinity;
  let north = -Infinity;
  for (const path of paths) {
    for (const [longitude, latitude] of path) {
      west = Math.min(west, longitude);
      east = Math.max(east, longitude);
      south = Math.min(south, latitude);
      north = Math.max(north, latitude);
    }
  }
  return [(west + east) / 2, (south + north) / 2];
}

function getBufferSurfaceFrameIssue(geometry: BufferSurfaceGeometry, radius: number) {
  const paths = getGeometryPaths(geometry);
  if (paths.some(crossesAntimeridian))
    return 'Split edges that cross the date line before buffering, or choose CPU.';
  const origin = getBufferSurfaceOrigin(paths);
  const [longitude, latitude] = origin;
  const nearestPole = [longitude, latitude < 0 ? -90 : 90];
  const frameLimit = Math.fround(
    Math.min(MAXIMUM_FRAME_RADIUS_METERS, greatCircleDistance(origin, nearestPole))
  );
  // A spherical azimuthal-equidistant projection preserves the distance from its origin.
  if (
    paths.some(path =>
      path.some(vertex => !(Math.fround(greatCircleDistance(origin, vertex) + radius) < frameLimit))
    )
  ) {
    return 'The WebGPU buffer exceeds its 1,000 km local frame or reaches a pole. Choose CPU or a smaller buffer.';
  }
  return undefined;
}

export function getBufferSelectionIssue({layer, rows, device, values}: BufferSelection) {
  const rowIssue = getFeatureRowIssue(rows.length);
  if (rowIssue) return rowIssue;
  const requestedRadius = Math.fround(Number(values?.['meters']));
  // The descriptor can inspect geometry before the caller chooses a radius. The run validates settings.
  const radius = Number.isFinite(requestedRadius) && requestedRadius > 0 ? requestedRadius : 0;
  let pointCount = 0;
  let surfaceCount = 0;
  for (const row of rows) {
    const geometry = layer.features[row]?.geometry;
    if (!geometry) continue;
    if (geometry.type === 'Point') {
      pointCount++;
      continue;
    }
    if (geometry.type === 'MultiPoint')
      return 'WebGPU buffer requires individual points. Choose CPU for a multipoint buffer.';
    if (++surfaceCount > MAXIMUM_SURFACE_FEATURES)
      return `The WebGPU buffer limit is ${MAXIMUM_SURFACE_FEATURES} line or polygon features per selection. Filter the selection or choose CPU.`;
    const {largestBuffer, workingBytes} = getSurfaceBufferSizing(geometry);
    const issue = getGeometryCapacityIssue(
      'GPUBufferSurface',
      largestBuffer,
      workingBytes,
      device?.limits
    );
    if (issue) return issue;
    const frameIssue = getBufferSurfaceFrameIssue(geometry, radius);
    if (frameIssue) return frameIssue;
  }
  const {largestBuffer, workingBytes} = getPointBufferSizing(pointCount);
  return getGeometryCapacityIssue('GPUPointBuffer', largestBuffer, workingBytes, device?.limits);
}

export function supportsBufferSelection(input: BufferSelection) {
  const issue = getBufferSelectionIssue(input);
  if (issue && input.engine === 'WebGPU') throw new Error(issue);
  return !issue;
}
