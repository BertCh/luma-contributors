// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPU_WGS84_FLATTENING,
  GPU_WGS84_SEMI_MAJOR_AXIS_METERS
} from '@luma-contributors/analysis/analysis-core';
import {toDegrees} from '@math.gl/core/matrix';

const SCALE_FACTOR = 0.9996;
const FLATTENING = GPU_WGS84_FLATTENING;
const ECCENTRICITY = Math.sqrt(FLATTENING * (2 - FLATTENING));
const THIRD_FLATTENING = FLATTENING / (2 - FLATTENING);
const RECTIFYING_RADIUS =
  (GPU_WGS84_SEMI_MAJOR_AXIS_METERS / (1 + THIRD_FLATTENING)) *
  (1 + THIRD_FLATTENING ** 2 / 4 + THIRD_FLATTENING ** 4 / 64);
const INVERSE_COEFFICIENTS = [
  THIRD_FLATTENING / 2 -
    (2 * THIRD_FLATTENING ** 2) / 3 +
    (37 * THIRD_FLATTENING ** 3) / 96 -
    THIRD_FLATTENING ** 4 / 360,
  THIRD_FLATTENING ** 2 / 48 + THIRD_FLATTENING ** 3 / 15 - (437 * THIRD_FLATTENING ** 4) / 1440,
  (17 * THIRD_FLATTENING ** 3) / 480 - (37 * THIRD_FLATTENING ** 4) / 840,
  (4397 * THIRD_FLATTENING ** 4) / 161280
];

/** Inverts northern WGS84 UTM using the fourth-order Krüger series (EPSG method 9807). */
export function utmToLngLat(easting: number, northing: number, zone: number): [number, number] {
  const east = (easting - 500000) / (SCALE_FACTOR * RECTIFYING_RADIUS);
  const north = northing / (SCALE_FACTOR * RECTIFYING_RADIUS);
  let conformalEast = east;
  let conformalNorth = north;
  for (let index = 0; index < INVERSE_COEFFICIENTS.length; index++) {
    const harmonic = 2 * (index + 1);
    const coefficient = INVERSE_COEFFICIENTS[index];
    conformalEast -= coefficient * Math.cos(harmonic * north) * Math.sinh(harmonic * east);
    conformalNorth -= coefficient * Math.sin(harmonic * north) * Math.cosh(harmonic * east);
  }
  const conformalLatitude = Math.asin(Math.sin(conformalNorth) / Math.cosh(conformalEast));
  const conformalIsometricLatitude = Math.asinh(Math.tan(conformalLatitude));
  let isometricLatitude = conformalIsometricLatitude;
  for (let iteration = 0; iteration < 6; iteration++) {
    isometricLatitude =
      conformalIsometricLatitude +
      ECCENTRICITY * Math.atanh(ECCENTRICITY * Math.tanh(isometricLatitude));
  }
  const latitude = Math.atan(Math.sinh(isometricLatitude));
  const longitudeOffset = Math.atan2(Math.sinh(conformalEast), Math.cos(conformalNorth));
  const centralMeridian = (zone - 1) * 6 - 180 + 3;
  return [centralMeridian + toDegrees(longitudeOffset), toDegrees(latitude)];
}
