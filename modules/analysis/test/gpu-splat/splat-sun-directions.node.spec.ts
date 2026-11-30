// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {
  getSplatSunDirection,
  getSplatSunDirections
} from '@luma-contributors/analysis/splat-analysis';
import oracle from './gpu-splat-solar-exposure-sun-oracle.json';

const RADIANS_PER_DEGREE = Math.PI / 180;
const EQUINOX = Date.UTC(2024, 2, 20);
const SOLSTICE = Date.UTC(2024, 5, 21);
const EQUATOR = {latitudeDegrees: 0, longitudeDegrees: 0};
const SWITZERLAND = {latitudeDegrees: 47.05, longitudeDegrees: 8.48};

it('accounts for the equation of time at the equinox and for longitude at the solstice', () => {
  const equinoxNoon = getSplatSunDirection({...EQUATOR, date: new Date(EQUINOX + 12 * 3600000)});
  // At 12 UTC, D = 8845 and the published USNO formula gives q = 358.510° and
  // right ascension = 0.338°. Thus q − RA wraps to about −1.83°, or −7.31 minutes.
  // At the equator the small declination (about 0.15°) changes zenith distance by <0.01°.
  expect(Math.abs(equinoxNoon.elevationDegrees - (90 - 1.83))).toBeLessThan(0.03);

  // Swiss solar noon is near 11:28 UTC: longitude advances mean noon by 33.92 min
  // and the equation of time retards true noon by about 1.9 min.
  let morning = SOLSTICE + 11 * 3600000;
  let afternoon = morning + 3600000;
  for (let iteration = 0; iteration < 30; iteration++) {
    const middle = (morning + afternoon) / 2;
    if (getSplatSunDirection({...SWITZERLAND, date: middle}).direction[0] > 0) morning = middle;
    else afternoon = middle;
  }
  const noon = (morning + afternoon) / 2;
  const observation = getSplatSunDirection({...SWITZERLAND, date: noon});
  expect(Math.abs((noon - SOLSTICE) / 60000 - (11 * 60 + 28))).toBeLessThan(1);
  expect(Math.abs(observation.elevationDegrees - (90 - 47.05 + 23.44))).toBeLessThan(0.03);
  expect(Math.abs(observation.azimuthDegrees - 180)).toBeLessThan(1e-5);
});

it('samples geometric daylight in UTC and clips a partial interval', () => {
  const hoursOfDaylight = (location: typeof EQUATOR, start: number) => {
    const samples = getSplatSunDirections({
      ...location,
      start,
      end: start + 86400000,
      stepMinutes: 1
    });
    expect(samples[0], 'first daylight sample faces east').toBeGreaterThan(0);
    expect(samples[samples.length - 4], 'last daylight sample faces west').toBeLessThan(0);
    let hours = 0;
    for (let index = 0; index < samples.length; index += 4) {
      expect(samples[index + 2]).toBeGreaterThan(0);
      hours += samples[index + 3];
    }
    return hours;
  };
  expect(Math.abs(hoursOfDaylight(EQUATOR, EQUINOX) - 12) * 60).toBeLessThan(2);
  const declination = 23.44 * RADIANS_PER_DEGREE;
  const latitude = SWITZERLAND.latitudeDegrees * RADIANS_PER_DEGREE;
  const expected =
    ((2 / 15) * Math.acos(-Math.tan(latitude) * Math.tan(declination))) / RADIANS_PER_DEGREE;
  expect(Math.abs(hoursOfDaylight(SWITZERLAND, SOLSTICE) - expected) * 60).toBeLessThan(2);

  const start = EQUINOX + 12 * 3600000;
  const samples = getSplatSunDirections({
    ...EQUATOR,
    start: new Date(start),
    end: start + 90 * 60000,
    stepMinutes: 60
  });
  expect(samples).toHaveLength(8);
  expect([samples[3], samples[7]]).toEqual([1, 0.5]);
  const firstMidpoint = getSplatSunDirection({...EQUATOR, date: start + 30 * 60000});
  expect(samples.slice(0, 3)).toEqual(Float32Array.from(firstMidpoint.direction));
  expect(
    getSplatSunDirections({...EQUATOR, start: EQUINOX, end: EQUINOX + 3600000, stepMinutes: 5})
  ).toHaveLength(0);
});

it('agrees with 20 independently generated PSA+ vectors within 0.03°', () => {
  expect(oracle).toHaveLength(20);
  expect(new Set(oracle.map(row => Date.parse(row.instant))).size).toBe(20);
  for (const {instant, direction, ...location} of oracle) {
    const result = getSplatSunDirection({...location, date: Date.parse(instant)});
    expect(Math.abs(Math.hypot(...result.direction) - 1)).toBeLessThan(1e-14);
    const dot = result.direction.reduce(
      (sum, component, axis) => sum + component * direction[axis],
      0
    );
    const error = Math.acos(Math.min(1, Math.max(-1, dot))) / RADIANS_PER_DEGREE;
    expect(error, `${instant} at ${JSON.stringify(location)}, angle error ${error}°`).toBeLessThan(
      0.03
    );
  }
});

it('rejects malformed input and allows an empty interval', () => {
  expect(() => getSplatSunDirection({...EQUATOR, latitudeDegrees: 91, date: EQUINOX})).toThrow(
    /latitudeDegrees/
  );
  expect(() => getSplatSunDirection({...EQUATOR, longitudeDegrees: -181, date: EQUINOX})).toThrow(
    /longitudeDegrees/
  );
  expect(() => getSplatSunDirection({...EQUATOR, date: new Date(NaN)})).toThrow(/date/);
  const empty = {...EQUATOR, start: EQUINOX, end: EQUINOX, stepMinutes: 15};
  expect(getSplatSunDirections(empty)).toHaveLength(0);
  expect(() => getSplatSunDirections({...empty, end: EQUINOX - 1})).toThrow(/end/);
  expect(() => getSplatSunDirections({...empty, stepMinutes: 0})).toThrow(/stepMinutes/);
});
