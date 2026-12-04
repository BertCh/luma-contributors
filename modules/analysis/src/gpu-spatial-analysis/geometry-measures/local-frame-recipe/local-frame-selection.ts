// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPU_EARTH_MEAN_RADIUS_METERS,
  GPU_WGS84_FLATTENING,
  GPU_WGS84_SEMI_MAJOR_AXIS_METERS
} from '../../../analysis-core/contracts/earth';
import {
  createGPULocalFrame,
  type GPULocalFrame
} from '../../../analysis-core/contracts/local-frame';
import {validateRequirement} from '../../../analysis-core/kernels/gpu-contributor-utils';

/** Maximum angle between the frame origin and any point of the declared extent.
 * Keeps the projection local and the spherical cap geodesically convex. */
export const GPU_LOCAL_FRAME_RECIPE_MAXIMUM_CAP_DEGREES = 5;

const RADIANS_PER_DEGREE = Math.PI / 180;
// The spherical forward provider switches to a polar formula very near a pole.
const MAXIMUM_ORIGIN_LATITUDE_DEGREES = 89.99;
const MINIMUM_FORWARD_TOLERANCE_METERS = 0.01;
// Distance scale endpoints are near one. Leave several ulps for the host calculations.
const SCALE_ROUNDING_MARGIN = 4 * Number.EPSILON;

/** Closed geographic extent in degrees. A west greater than east crosses the antimeridian. */
export type GPULocalFrameExtent = readonly [
  west: number,
  south: number,
  east: number,
  north: number
];

export type GPULocalFrameObjective = 'distance' | 'area';

/** Lower and upper bounds on a dimensionless planar-to-reference ratio. */
export type GPULocalFrameScaleInterval = Readonly<{minimum: number; maximum: number}>;

/** Mathematical projection scale, before any GPU patch fitting or rounding. */
export type GPULocalFrameScaleBound =
  | Readonly<{
      objective: 'distance';
      /** Euclidean distance divided by great-circle distance on the mean Earth sphere. */
      sphere: GPULocalFrameScaleInterval;
      /** Euclidean distance divided by WGS84 ellipsoidal geodesic distance. */
      wgs84: GPULocalFrameScaleInterval;
    }>
  | Readonly<{
      objective: 'area';
      /** Projected area divided by WGS84 ellipsoidal area for the same continuously mapped region. */
      wgs84: GPULocalFrameScaleInterval;
    }>;

export type GPULocalFrameSelection = Readonly<{
  frame: GPULocalFrame;
  extent: GPULocalFrameExtent;
  /** Continuous longitude branch starting at west, with 360 added to east for a wrapped extent. */
  continuousBounds: GPULocalFrameExtent;
  maximumCentralAngleRadians: number;
  /** Requested forward patch fit tolerance, including room for the float32 evaluator. */
  forwardToleranceMeters: number;
  scaleBound: GPULocalFrameScaleBound;
}>;

/** Uses the wrapped midpoint and certifies the selected projection on the declared extent. */
export function selectGPULocalFrame(
  extent: GPULocalFrameExtent,
  objective: GPULocalFrameObjective,
  id = 'local-frame-recipe'
): GPULocalFrameSelection {
  validateRequirement(
    id,
    objective === 'distance' || objective === 'area',
    "objective must be 'distance' or 'area'"
  );
  validateRequirement(
    id,
    Array.isArray(extent) && extent.length === 4,
    'extent must contain four degree coordinates [west, south, east, north]'
  );
  const [west, south, east, north] = extent;
  validateRequirement(
    id,
    Number.isFinite(west) &&
      Number.isFinite(east) &&
      west >= -180 &&
      west <= 180 &&
      east >= -180 &&
      east <= 180,
    'extent west and east must be finite degrees in [-180, 180]'
  );
  validateRequirement(
    id,
    Number.isFinite(south) && Number.isFinite(north) && south > -90 && north < 90 && south < north,
    'extent latitudes must satisfy -90 < south < north < 90 degrees'
  );

  const wraps = west > east;
  const continuousEast = wraps ? east + 360 : east;
  const longitudeSpan = continuousEast - west;
  validateRequirement(
    id,
    longitudeSpan > 0 && longitudeSpan <= 180 && (!wraps || (west < 180 && east > -180)),
    'extent longitude span must be in (0, 180] degrees, with wrapped endpoints inside (-180, 180)'
  );
  const midpointLongitude = west + longitudeSpan / 2;
  const midpointLatitude = south + (north - south) / 2;
  validateRequirement(
    id,
    Math.abs(midpointLatitude) <= MAXIMUM_ORIGIN_LATITUDE_DEGREES,
    `extent midpoint latitude must be within ±${MAXIMUM_ORIGIN_LATITUDE_DEGREES} degrees`
  );
  const originLongitude = midpointLongitude > 180 ? midpointLongitude - 360 : midpointLongitude;
  const originLatitudeRadians = midpointLatitude * RADIANS_PER_DEGREE;
  const halfLongitudeHaversine = Math.sin((longitudeSpan * RADIANS_PER_DEGREE) / 4) ** 2;

  // For a fixed latitude, the farthest longitude is an endpoint. At that longitude the
  // center-point dot product is A cos(latitude) + B sin(latitude) with A >= 0, so its
  // minimum is at a latitude endpoint too. Use haversines to avoid cancellation for tiny extents.
  const cornerHaversine = (latitude: number) =>
    Math.sin(((latitude - midpointLatitude) * RADIANS_PER_DEGREE) / 2) ** 2 +
    Math.cos(latitude * RADIANS_PER_DEGREE) *
      Math.cos(originLatitudeRadians) *
      halfLongitudeHaversine;
  const maximumCentralAngleRadians =
    2 * Math.asin(Math.sqrt(Math.max(cornerHaversine(south), cornerHaversine(north))));
  validateRequirement(
    id,
    maximumCentralAngleRadians <= GPU_LOCAL_FRAME_RECIPE_MAXIMUM_CAP_DEGREES * RADIANS_PER_DEGREE,
    `extent must fit within ${GPU_LOCAL_FRAME_RECIPE_MAXIMUM_CAP_DEGREES} degrees of its wrapped midpoint`
  );

  const frame = createGPULocalFrame({
    kind: objective === 'distance' ? 'azimuthal-equidistant' : 'lambert-equal-area',
    origin: [originLongitude, midpointLatitude],
    datum: 'EPSG:4326'
  });

  // A split branch's compiler origin can be away from the frame origin. Allow for
  // the span between two points in the cap and for rounding per axis in the fitter.
  const fitCoordinateScale = 2 * GPU_WGS84_SEMI_MAJOR_AXIS_METERS * maximumCentralAngleRadians;
  const float32Spacing = 2 ** (Math.floor(Math.log2(Math.max(fitCoordinateScale, 2 ** -126))) - 23);
  return Object.freeze({
    frame,
    extent: Object.freeze([west, south, east, north] as const),
    continuousBounds: Object.freeze([west, south, continuousEast, north] as const),
    maximumCentralAngleRadians,
    forwardToleranceMeters: Math.max(
      MINIMUM_FORWARD_TOLERANCE_METERS,
      2 * Math.SQRT2 * float32Spacing
    ),
    scaleBound: getScaleBound(objective, maximumCentralAngleRadians)
  });
}

function getScaleBound(
  objective: GPULocalFrameObjective,
  maximumAngle: number
): GPULocalFrameScaleBound {
  if (objective === 'area') {
    return Object.freeze({objective, wgs84: Object.freeze({minimum: 1, maximum: 1})});
  }

  // The radial derivative is one; the ratio of parallel-circle radii is c/sin(c).
  // The spherical short arc stays in the cap, and the planar segment stays in the disk.
  // Integrating in the two directions bounds the point-to-point Euclidean/geodesic ratio.
  const angleSquared = maximumAngle ** 2;
  // c/sin(c) = 1 + c²/6 + 7c⁴/360 + O(c⁶). Below 0.001 rad the omitted
  // term is below 3e-21. Round the result outward even when the sum rounds to one.
  const transverseScale =
    maximumAngle < 0.001
      ? 1 + angleSquared / 6 + (7 * angleSquared ** 2) / 360
      : maximumAngle / Math.sin(maximumAngle);
  const maximumSphere = transverseScale + SCALE_ROUNDING_MARGIN;

  // The WGS84 metric in geodetic coordinates replaces the sphere radius with M (meridional)
  // and N (prime vertical) in the two orthogonal directions. M and N both lie in
  // [a(1-e²), a/sqrt(1-e²)]. These pointwise inequalities also hold for shortest paths.
  const oneMinusEccentricitySquared = (1 - GPU_WGS84_FLATTENING) ** 2;
  const minimumCurvatureRadius = GPU_WGS84_SEMI_MAJOR_AXIS_METERS * oneMinusEccentricitySquared;
  const maximumCurvatureRadius =
    GPU_WGS84_SEMI_MAJOR_AXIS_METERS / Math.sqrt(oneMinusEccentricitySquared);
  return Object.freeze({
    objective,
    sphere: Object.freeze({minimum: 1, maximum: maximumSphere}),
    wgs84: Object.freeze({
      minimum: GPU_EARTH_MEAN_RADIUS_METERS / maximumCurvatureRadius - SCALE_ROUNDING_MARGIN,
      maximum:
        maximumSphere * (GPU_EARTH_MEAN_RADIUS_METERS / minimumCurvatureRadius) +
        SCALE_ROUNDING_MARGIN
    })
  });
}
