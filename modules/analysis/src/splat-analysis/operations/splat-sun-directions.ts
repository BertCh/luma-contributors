// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

const RADIANS_PER_DEGREE = Math.PI / 180;
const MILLISECONDS_PER_HOUR = 3600000;
const MILLISECONDS_PER_DAY = 24 * MILLISECONDS_PER_HOUR;
const J2000_MILLISECONDS = Date.UTC(2000, 0, 1, 12);

type SplatSolarLocation = {
  /** Latitude in [-90, 90], positive north. */
  latitudeDegrees: number;
  /** Longitude in [-180, 180], positive east. */
  longitudeDegrees: number;
};

/** Geographic observer location and UTC instant for one solar direction. */
export type SplatSunDirectionOptions = SplatSolarLocation & {
  /** UTC instant as a Date or Unix epoch milliseconds. */
  date: Date | number;
};

/** Geometric solar position in the observer's east, north, up frame. */
export type SplatSunDirection = {
  /** Degrees clockwise from north, in [0, 360). At exact zenith or nadir returns zero. */
  azimuthDegrees: number;
  /** Degrees above the geometric horizon; negative at night. */
  elevationDegrees: number;
  /** Unit vector toward the solar centre, ordered east, north, up. */
  direction: [east: number, north: number, up: number];
};

/** Geographic observer location and UTC intervals for daylight sampling. */
export type SplatSunDirectionsOptions = SplatSolarLocation & {
  /** Inclusive start of sampling, as a Date or Unix epoch milliseconds. */
  start: Date | number;
  /** Exclusive end of sampling, as a Date or Unix epoch milliseconds. */
  end: Date | number;
  /** Positive interval length in minutes. The final interval may be shorter. */
  stepMinutes: number;
};

/**
 * Computes a geometric sun vector with float64 arithmetic using the US Naval Observatory's
 * [Computing Approximate Solar Coordinates](https://aa.usno.navy.mil/faq/sun_approx)
 * and the resulting equation of time. The published angular accuracy is about one arcminute
 * within two centuries of 2000. Allow roughly 0.03 degrees in the direction with UTC used as
 * mean Earth rotation time and solar parallax neglected. Azimuth near the zenith or nadir is
 * more sensitive than the direction itself. No atmospheric refraction or time-zone conversion
 * is applied. Rotate the result if the local Cartesian scene axes differ from east, north, up.
 */
export function getSplatSunDirection(options: SplatSunDirectionOptions): SplatSunDirection {
  const location = getSolarLocation('getSplatSunDirection', options);
  return getSolarPosition(location, getInstant('getSplatSunDirection', 'date', options.date));
}

/**
 * Samples each interval's midpoint over [start, end). Returns packed float32
 * (east, north, up, hours) rows only for positive geometric elevation, with the interval's
 * duration as its weight. Sunrise and sunset are resolved at the sampling interval scale.
 * Angles use the same float64 calculation and accuracy as {@link getSplatSunDirection}.
 * UTC inputs require no time-zone logic. Rotate directions into the local scene axes if
 * they differ from east, north, up. A wholly nighttime interval returns a zero-row schedule.
 * Use batches if the result exceeds the GPU direction cap.
 */
export function getSplatSunDirections(options: SplatSunDirectionsOptions): Float32Array {
  const identifier = 'getSplatSunDirections';
  const location = getSolarLocation(identifier, options);
  const start = getInstant(identifier, 'start', options.start);
  const end = getInstant(identifier, 'end', options.end);
  if (end < start) throw new Error(`${identifier} end must be at or after start`);
  const step = options.stepMinutes * 60000;
  if (!Number.isFinite(step) || step <= 0) {
    throw new Error(`${identifier} stepMinutes must be positive and finite in milliseconds`);
  }
  const duration = end - start;
  const intervalCount = Math.ceil(duration / step);
  if (intervalCount > Math.floor(0xffffffff / 4)) {
    throw new Error(`${identifier} stepMinutes and date range must fit 4294967295 packed words`);
  }
  const rows: number[] = [];
  for (let index = 0; index < intervalCount; index++) {
    const begin = index * step;
    const length = Math.min(step, duration - begin);
    if (length <= 0) break;
    const {direction} = getSolarPosition(location, start + begin + length / 2);
    if (direction[2] > 0) {
      rows.push(...direction, length / MILLISECONDS_PER_HOUR);
    }
  }
  return new Float32Array(rows);
}

function getInstant(identifier: string, name: string, date: Date | number): number {
  const milliseconds = typeof date === 'number' ? date : date?.getTime();
  if (!Number.isFinite(milliseconds) || Math.abs(milliseconds) > 8640000000000000) {
    throw new Error(`${identifier} ${name} must be a finite UTC instant in the Date range`);
  }
  return milliseconds;
}

function getSolarLocation(identifier: string, options: SplatSolarLocation) {
  const {latitudeDegrees, longitudeDegrees} = options;
  if (!Number.isFinite(latitudeDegrees) || Math.abs(latitudeDegrees) > 90) {
    throw new Error(`${identifier} latitudeDegrees must be in [-90, 90]`);
  }
  if (!Number.isFinite(longitudeDegrees) || Math.abs(longitudeDegrees) > 180) {
    throw new Error(`${identifier} longitudeDegrees must be in [-180, 180]`);
  }
  const latitude = latitudeDegrees * RADIANS_PER_DEGREE;
  return {longitudeDegrees, latitudeSine: Math.sin(latitude), latitudeCosine: Math.cos(latitude)};
}

function wrapDegrees(value: number): number {
  return ((value % 360) + 360) % 360;
}

function getSolarPosition(
  location: ReturnType<typeof getSolarLocation>,
  milliseconds: number
): SplatSunDirection {
  const days = (milliseconds - J2000_MILLISECONDS) / MILLISECONDS_PER_DAY;
  const anomaly = wrapDegrees(357.529 + 0.98560028 * days) * RADIANS_PER_DEGREE;
  const meanLongitude = wrapDegrees(280.459 + 0.98564736 * days);
  const eclipticLongitude =
    (meanLongitude + 1.915 * Math.sin(anomaly) + 0.02 * Math.sin(2 * anomaly)) * RADIANS_PER_DEGREE;
  const obliquity = (23.439 - 0.00000036 * days) * RADIANS_PER_DEGREE;
  const rightAscension = Math.atan2(
    Math.cos(obliquity) * Math.sin(eclipticLongitude),
    Math.cos(eclipticLongitude)
  );
  const declinationSine = Math.sin(obliquity) * Math.sin(eclipticLongitude);
  const declinationCosine = Math.sqrt(1 - declinationSine ** 2);
  const equationOfTimeDegrees =
    wrapDegrees(meanLongitude - rightAscension / RADIANS_PER_DEGREE + 180) - 180;
  const utcDegrees = wrapDegrees(
    ((milliseconds % MILLISECONDS_PER_DAY) / MILLISECONDS_PER_DAY) * 360
  );
  const hourAngle =
    wrapDegrees(utcDegrees - 180 + location.longitudeDegrees + equationOfTimeDegrees) *
    RADIANS_PER_DEGREE;
  const meridian = declinationCosine * Math.cos(hourAngle);
  const east = -declinationCosine * Math.sin(hourAngle);
  const north = location.latitudeCosine * declinationSine - location.latitudeSine * meridian;
  const up = location.latitudeSine * declinationSine + location.latitudeCosine * meridian;
  return {
    azimuthDegrees:
      east === 0 && north === 0 ? 0 : wrapDegrees(Math.atan2(east, north) / RADIANS_PER_DEGREE),
    elevationDegrees: Math.atan2(up, Math.hypot(east, north)) / RADIANS_PER_DEGREE,
    direction: [east, north, up]
  };
}
