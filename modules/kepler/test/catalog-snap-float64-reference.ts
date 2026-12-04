// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {CPUNearestSegment} from '../../analysis/src/gpu-network/map-matching/nearest-segment/index';
import {getCertifiedOrientationDecisionOnCPU} from '../../analysis/src/analysis-core/certified-decision/cpu-certified-decision';
import type {CatalogFeatureCollection, CatalogPosition} from '../src/analysis/catalog-geojson';

/** Exhaustive reference for the fixtures, using a unit direction and the reconstructed foot. */
export function referenceNearestSegment<Segment extends CPUNearestSegment>(
  segments: readonly Segment[],
  point: CatalogPosition,
  maximumDistance: number
) {
  const projections = segments.map(segment => {
    const {start, end} = segment;
    const horizontal = end[0] - start[0];
    const vertical = end[1] - start[1];
    if (maximumDistance === 0) {
      // Independently establish containment before computing any fractional projection.
      const inBox =
        point[0] >= Math.min(start[0], end[0]) &&
        point[0] <= Math.max(start[0], end[0]) &&
        point[1] >= Math.min(start[1], end[1]) &&
        point[1] <= Math.max(start[1], end[1]);
      if (!inBox || getCertifiedOrientationDecisionOnCPU(start, end, point) !== 0) {
        return {segment, fraction: 0, distance: Infinity};
      }
      const axis = Math.abs(horizontal) >= Math.abs(vertical) ? 0 : 1;
      const span = end[axis] - start[axis];
      return {segment, fraction: span === 0 ? 0 : (point[axis] - start[axis]) / span, distance: 0};
    }
    const length = Math.hypot(horizontal, vertical);
    const fromStartHorizontal = point[0] - start[0];
    const fromStartVertical = point[1] - start[1];
    const along = length
      ? fromStartHorizontal * (horizontal / length) + fromStartVertical * (vertical / length)
      : 0;
    const fraction = length ? Math.max(0, Math.min(1, along / length)) : 0;
    const distance = Math.hypot(
      fromStartHorizontal - fraction * horizontal,
      fromStartVertical - fraction * vertical
    );
    return {segment, fraction, distance};
  });
  return (
    projections
      .filter(result => result.distance <= maximumDistance)
      .sort(
        (first, second) =>
          first.distance - second.distance ||
          first.segment.edgeIndex - second.segment.edgeIndex ||
          first.segment.endIndex - second.segment.endIndex
      )[0] ?? null
  );
}

export const PRECISION_SEGMENTS: readonly CPUNearestSegment[] = [
  {edgeIndex: 0, endIndex: 1, start: [0, 500_000], end: [100, 500_000]},
  {edgeIndex: 1, endIndex: 1, start: [0, 500_020], end: [100, 500_020]}
];
export const PRECISION_LINES: CatalogFeatureCollection = {
  type: 'FeatureCollection',
  features: PRECISION_SEGMENTS.map(({start, end}, index) => ({
    id: index === 0 ? 'lower-road' : 'upper-road',
    geometry: {type: 'LineString', coordinates: [start, end]}
  }))
};
export const PRECISION_POINTS: readonly CatalogPosition[] = [
  [50, 500_010 - 1 / 128],
  [50, 500_010 + 1 / 128]
];
export const PRECISION_RADIUS = 10 - 1 / 128;
