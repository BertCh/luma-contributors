// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {SatelliteDirection} from './sky-visibility-dilution-oracle';

/** Three equally spaced satellites at 30 degrees, plus one at zenith. */
export const ANALYTIC_DIRECTIONS: readonly SatelliteDirection[] = [
  [0, 30],
  [120, 30],
  [240, 30],
  [0, 90]
];

/** GDOP, PDOP, HDOP and VDOP, derived from variances [8/9, 8/9, 16/3, 7/3]. */
export const ANALYTIC_DILUTION = [Math.sqrt(85) / 3, 8 / 3, 4 / 3, Math.sqrt(16 / 3)];

export const HIGH_ELEVATION_DIRECTIONS: readonly SatelliteDirection[] = [
  [0, 70],
  [120, 70],
  [240, 70],
  [0, 90]
];

/** Grouped and interleaved repetitions exercise accumulated float32 error at the 128-row cap. */
export function getHighElevationFrames(): SatelliteDirection[][] {
  return [
    HIGH_ELEVATION_DIRECTIONS.flatMap(direction => Array<SatelliteDirection>(32).fill(direction)),
    Array.from({length: 128}, (_, row) => HIGH_ELEVATION_DIRECTIONS[row % 4])
  ];
}

/** Brackets a positive exact threshold with adjacent uploaded float32 values. */
export function bracketFloat32(threshold: number): readonly [lower: number, upper: number] {
  const view = new DataView(new ArrayBuffer(4));
  view.setFloat32(0, threshold);
  const rounded = view.getFloat32(0);
  const bits = view.getUint32(0);
  view.setUint32(0, rounded < threshold ? bits + 1 : bits - 1);
  const adjacent = view.getFloat32(0);
  return rounded < threshold ? [rounded, adjacent] : [adjacent, rounded];
}

/**
 * Float64 topocentric fixture generated from the rounded ISS TEME position published by
 * python-sgp4 (MIT), https://pypi.org/project/sgp4/#usage. The example is at 2019-12-09 20:42 UTC.
 * A fixed WGS84 observer at 22 degrees south, 157 degrees east and sea level uses a Greenwich
 * rotation with UTC as UT1 and zero polar motion. This is fixture geometry only.
 */
export function getPropagatedDirectionFixture(): SatelliteDirection {
  const radiansPerDegree = Math.PI / 180;
  const latitude = -22 * radiansPerDegree;
  const longitude = 157 * radiansPerDegree;
  const elapsedDays = 2_458_826.5 + 0.8625 - 2_451_545.0;
  const centuries = elapsedDays / 36_525;
  const greenwichDegrees =
    (280.46061837 +
      360.98564736629 * elapsedDays +
      0.000387933 * centuries ** 2 -
      centuries ** 3 / 38_710_000) %
    360;
  const greenwich = greenwichDegrees * radiansPerDegree;
  const [temeFirst, temeSecond, temeThird] = [-6088.92, -936.13, -2866.44];
  const equatorialRadiusKilometers = 6378.137;
  const eccentricitySquared = 0.00669437999014;
  const radius =
    equatorialRadiusKilometers / Math.sqrt(1 - eccentricitySquared * Math.sin(latitude) ** 2);
  const deltaFirst =
    Math.cos(greenwich) * temeFirst +
    Math.sin(greenwich) * temeSecond -
    radius * Math.cos(latitude) * Math.cos(longitude);
  const deltaSecond =
    -Math.sin(greenwich) * temeFirst +
    Math.cos(greenwich) * temeSecond -
    radius * Math.cos(latitude) * Math.sin(longitude);
  const deltaThird = temeThird - radius * (1 - eccentricitySquared) * Math.sin(latitude);
  const alongMeridian = Math.cos(longitude) * deltaFirst + Math.sin(longitude) * deltaSecond;
  const east = -Math.sin(longitude) * deltaFirst + Math.cos(longitude) * deltaSecond;
  const north = -Math.sin(latitude) * alongMeridian + Math.cos(latitude) * deltaThird;
  const up = Math.cos(latitude) * alongMeridian + Math.sin(latitude) * deltaThird;
  return [
    (Math.atan2(east, north) / radiansPerDegree + 360) % 360,
    Math.atan2(up, Math.hypot(east, north)) / radiansPerDegree
  ];
}
