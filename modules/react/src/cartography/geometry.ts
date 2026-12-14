// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {type PolygonDataset, validatePolygonDataset} from '../statistics/types';

/** A Deck polygon is one part. Preserve the original feature row through tessellation and picking. */
export type PolygonPart = {
  row: number;
  polygon: {positions: Float32Array; holeIndices: number[]};
};

// Dataset identity is the geometry revision. Keep the same Deck data across method switches.
const partsByDataset = new WeakMap<PolygonDataset, {parts: PolygonPart[]; offsets: Uint32Array}>();
const linksByDataset = new WeakMap<PolygonDataset, LinkTarget[]>();
const projectedLinksByDataset = new WeakMap<PolygonDataset, LinkTarget[]>();

export function getPolygonParts(data: PolygonDataset) {
  const cached = partsByDataset.get(data);
  if (cached) return cached;
  validatePolygonDataset(data);
  const {count, vertices, ringOffsets, polygonOffsets, featureOffsets} = data;
  const parts: PolygonPart[] = [];
  // Empty parts don't reach Deck. Record the drawable offsets for selection.
  const offsets = new Uint32Array(count + 1);
  for (let row = 0; row < count; row++) {
    for (let part = featureOffsets[row]; part < featureOffsets[row + 1]; part++) {
      const start = polygonOffsets[part];
      const end = polygonOffsets[part + 1];
      if (start === end) continue;
      const firstVertex = ringOffsets[start];
      if (ringOffsets[start + 1] - firstVertex < 3) continue;
      const holeIndices: number[] = [];
      for (let hole = start + 1; hole < end; hole++) {
        if (ringOffsets[hole + 1] > ringOffsets[hole]) {
          holeIndices.push(2 * (ringOffsets[hole] - firstVertex));
        }
      }
      const positions = vertices.subarray(2 * firstVertex, 2 * ringOffsets[end]);
      parts.push({row, polygon: {positions, holeIndices}});
    }
    offsets[row + 1] = parts.length;
  }
  const result = {parts, offsets};
  partsByDataset.set(data, result);
  return result;
}

export type LinkTarget = {row: number; center: [number, number]};

export type LinkSegment = {
  row: number;
  source: [number, number];
  target: [number, number];
};

function wrapLongitude(longitude: number): number {
  return longitude >= -180 && longitude <= 180
    ? longitude
    : longitude - 360 * Math.floor((longitude + 180) / 360);
}

/** Split geographic links at the meridian before submitting a single Deck draw. */
export function getLinkSegments(
  source: LinkTarget,
  targets: LinkTarget[],
  geographic: boolean
): LinkSegment[] {
  const segments: LinkSegment[] = [];
  const [sourceLongitude, sourceLatitude] = source.center;
  for (const {row, center: target} of targets) {
    if (row === source.row) continue;
    const [targetLongitude, targetLatitude] = target;
    const delta = targetLongitude - sourceLongitude;
    if (!geographic || Math.abs(delta) <= 180) {
      segments.push({row, source: source.center, target});
      continue;
    }
    const travel = wrapLongitude(delta);
    if (travel === 0) {
      segments.push({row, source: source.center, target: [sourceLongitude, targetLatitude]});
      continue;
    }
    const boundary = travel > 0 ? 180 : -180;
    const fraction = (boundary - sourceLongitude) / travel;
    const latitude = sourceLatitude + fraction * (targetLatitude - sourceLatitude);
    if (fraction > 0) {
      segments.push({row, source: source.center, target: [boundary, latitude]});
    }
    if (fraction < 1) {
      segments.push({row, source: [-boundary, latitude], target});
    }
  }
  return segments;
}

type Center = {area: number; longitude: number; latitude: number};

/** Accumulate each ring in a continuous frame from its first vertex. */
function getRingCenter(
  vertices: Float32Array,
  start: number,
  end: number,
  geographic: boolean
): Center {
  if (start === end) return {area: 0, longitude: 0, latitude: 0};
  const originLongitude = vertices[2 * start];
  const originLatitude = vertices[2 * start + 1];
  let previousLongitude = 0;
  let previousLatitude = 0;
  let signedArea = 0;
  let longitudeMoment = 0;
  let latitudeMoment = 0;
  for (let index = start + 1; index < end; index++) {
    const longitude = geographic
      ? previousLongitude + wrapLongitude(vertices[2 * index] - vertices[2 * (index - 1)])
      : vertices[2 * index] - originLongitude;
    const latitude = vertices[2 * index + 1] - originLatitude;
    const cross = previousLongitude * latitude - previousLatitude * longitude;
    signedArea += cross;
    longitudeMoment += (previousLongitude + longitude) * cross;
    latitudeMoment += (previousLatitude + latitude) * cross;
    previousLongitude = longitude;
    previousLatitude = latitude;
  }
  // The closing edge ends at the local origin and contributes zero to the moments.
  const longitude = originLongitude + (signedArea ? longitudeMoment / (3 * signedArea) : 0);
  return {
    area: Math.abs(signedArea),
    longitude: geographic ? wrapLongitude(longitude) : longitude,
    latitude: originLatitude + (signedArea ? latitudeMoment / (3 * signedArea) : 0)
  };
}

/** Display centroids in a common longitude frame, subtracting holes independently of winding. */
export function getLinkTargets(data: PolygonDataset, geographic = true): LinkTarget[] {
  const cache = geographic ? linksByDataset : projectedLinksByDataset;
  const cached = cache.get(data);
  if (cached) return cached;
  validatePolygonDataset(data);
  const {vertices, ringOffsets, polygonOffsets, featureOffsets} = data;
  const targets: LinkTarget[] = Array.from({length: data.count}, (_, row) => {
    const firstRing = polygonOffsets[featureOffsets[row]];
    const firstVertex = ringOffsets[firstRing];
    if (firstVertex === ringOffsets[polygonOffsets[featureOffsets[row + 1]]]) {
      return {row, center: [0, 0]};
    }
    const parts: {
      exterior: Center;
      area: number;
      longitudeMoment: number;
      latitudeMoment: number;
    }[] = [];
    let reference: Center | undefined;
    for (let part = featureOffsets[row]; part < featureOffsets[row + 1]; part++) {
      const first = polygonOffsets[part];
      const end = polygonOffsets[part + 1];
      if (first === end) continue;
      const exterior = getRingCenter(
        vertices,
        ringOffsets[first],
        ringOffsets[first + 1],
        geographic
      );
      // Largest shell chooses the frame. Break ties by longitude independently of part order.
      if (
        !reference ||
        exterior.area > reference.area ||
        (exterior.area === reference.area && exterior.longitude > reference.longitude)
      ) {
        reference = exterior;
      }
      let area = exterior.area;
      let longitudeMoment = 0;
      let latitudeMoment = 0;
      for (let ring = first + 1; ring < end; ring++) {
        const hole = getRingCenter(vertices, ringOffsets[ring], ringOffsets[ring + 1], geographic);
        const longitude = hole.longitude - exterior.longitude;
        area -= hole.area;
        longitudeMoment -= hole.area * (geographic ? wrapLongitude(longitude) : longitude);
        latitudeMoment -= hole.area * (hole.latitude - exterior.latitude);
      }
      parts.push({exterior, area, longitudeMoment, latitudeMoment});
    }
    if (!reference) return {row, center: [0, 0]};
    let area = 0;
    let longitudeMoment = 0;
    let latitudeMoment = 0;
    for (const part of parts) {
      const longitude = part.exterior.longitude - reference.longitude;
      area += part.area;
      longitudeMoment +=
        part.longitudeMoment + part.area * (geographic ? wrapLongitude(longitude) : longitude);
      latitudeMoment +=
        part.latitudeMoment + part.area * (part.exterior.latitude - reference.latitude);
    }
    if (!area) return {row, center: [vertices[2 * firstVertex], vertices[2 * firstVertex + 1]]};
    const longitude = reference.longitude + longitudeMoment / area;
    return {
      row,
      center: [
        geographic ? wrapLongitude(longitude) : longitude,
        reference.latitude + latitudeMoment / area
      ]
    };
  });
  cache.set(data, targets);
  return targets;
}
