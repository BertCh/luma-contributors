// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPU_EARTH_MEAN_RADIUS_METERS} from '../../analysis-core/contracts/earth';
import type {GPUAnalysisCoordinateModel} from '../ontology/analysis-experience/analysis-experience-types';

/**
 * Neighbour rank `k` of the k-distance curve when the caller gives none. Schubert et al. (2017,
 * "DBSCAN Revisited, Revisited", section 4.2) use `k = 2 * dimension - 1` for the sorted
 * k-distance plot, which is 3 in two dimensions.
 */
export const GPU_ANALYSIS_DEFAULT_NEIGHBOR_RANK = 3;

/**
 * Largest neighbour rank accepted. The search keeps the `k` best candidates of each point in a
 * sorted list that is updated by insertion, so the cost per candidate grows with `k`; 64 is far
 * above any rank used to pick a distance band or a DBSCAN radius.
 */
export const GPU_ANALYSIS_MAXIMUM_NEIGHBOR_RANK = 64;

/** The k-distance curve is reduced to this many evenly spaced quantiles, enough to draw and to find a knee. */
export const GPU_ANALYSIS_K_DISTANCE_QUANTILE_COUNT = 512;

/**
 * Width, height and diagonal of an extent `[west, south, east, north]`, the way the spacing
 * statistics measure their own: planar extents in coordinate units; geographic extents in metres
 * on the sphere of radius `GPU_EARTH_MEAN_RADIUS_METERS`, the width being the arc along the
 * parallel at the middle latitude (times the cosine of that latitude) and the height the meridian
 * arc. A geographic extent whose west is greater than its east crosses the antimeridian, and its
 * width is the arc from west eastwards to east (east minus west plus 360 degrees).
 */
export function getGPUAnalysisExtentSizes(
  extent: readonly [number, number, number, number],
  coordinateModel: GPUAnalysisCoordinateModel
): {width: number; height: number; diagonal: number} {
  const sizes =
    coordinateModel === 'geographic'
      ? getGeographicExtentSizes(extent)
      : {width: extent[2] - extent[0], height: extent[3] - extent[1]};
  return {...sizes, diagonal: Math.hypot(sizes.width, sizes.height)};
}

function getGeographicExtentSizes(extent: readonly [number, number, number, number]): {
  width: number;
  height: number;
} {
  const radiansPerDegree = Math.PI / 180;
  const middleLatitude = ((extent[1] + extent[3]) / 2) * radiansPerDegree;
  const arcDegrees = extent[2] >= extent[0] ? extent[2] - extent[0] : extent[2] - extent[0] + 360;
  return {
    width: GPU_EARTH_MEAN_RADIUS_METERS * Math.cos(middleLatitude) * arcDegrees * radiansPerDegree,
    height: GPU_EARTH_MEAN_RADIUS_METERS * (extent[3] - extent[1]) * radiansPerDegree
  };
}
