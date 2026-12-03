// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/**
 * Native Kepler Arrow selection averages vertices, skipping the first vertex of each ring.
 * For existing Arrow sources, compute this from the source before render preparation closes rings.
 */
export function getArrowSelectionRepresentative(value: unknown): [number, number] | null {
  if (!value || typeof value !== 'object' || !('type' in value) || !('coordinates' in value))
    return null;
  const geometry = value as {type: string; coordinates: unknown[]};
  let vertices: unknown[];
  switch (geometry.type) {
    case 'Point':
      vertices = [geometry.coordinates];
      break;
    case 'MultiPoint':
    case 'LineString':
      vertices = geometry.coordinates;
      break;
    case 'MultiLineString':
      vertices = geometry.coordinates.flat();
      break;
    case 'Polygon':
      vertices = geometry.coordinates.flatMap(ring => (Array.isArray(ring) ? ring.slice(1) : []));
      break;
    case 'MultiPolygon':
      vertices = geometry.coordinates.flatMap(polygon =>
        Array.isArray(polygon)
          ? polygon.flatMap(ring => (Array.isArray(ring) ? ring.slice(1) : []))
          : []
      );
      break;
    default:
      return null;
  }
  if (!vertices.length) return null;
  let longitudeSum = 0;
  let latitudeSum = 0;
  for (const vertex of vertices) {
    if (!Array.isArray(vertex) || !Number.isFinite(vertex[0]) || !Number.isFinite(vertex[1]))
      return null;
    longitudeSum += vertex[0];
    latitudeSum += vertex[1];
  }
  const center: [number, number] = [longitudeSum / vertices.length, latitudeSum / vertices.length];
  return center.every(value => Number.isFinite(value) && Number.isFinite(Math.fround(value)))
    ? center
    : null;
}
