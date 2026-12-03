// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {computeTrajectoryRecursionsOnCPU} from '../../../src/gpu-spatial-analysis/trajectory-recursion/cpu-trajectory-recursions-operation';
import {
  circleIntervalFixtures,
  clockIntervalFixtures,
  horizontalTrack,
  publicationMidpointFixture,
  recursionIntervalFixtures,
  tiedEntryPrecisionFixture,
  wideEndpointResidualFixture
} from './extreme-interval-fixtures';
import {getExtremeEncounterOracle, getExtremeRecursionOracle} from './extreme-interval-oracle';

it('calculates short overlaps and a gap before float32 track-relative publication', () => {
  const clock = 2 ** 25;
  for (const encoding of ['float32', 'words'] as const) {
    const [short, midpoint, stationary, gap, late] = clockIntervalFixtures;
    for (const {tracks, radius} of [short, midpoint]) {
      expect(getExtremeEncounterOracle(tracks, radius, encoding)).toEqual({
        firstTime: clock + 0.625,
        closestTime: clock + 0.75,
        minimumDistance: 0,
        duration: 0.25
      });
      expect(getExtremeEncounterOracle([tracks[1], tracks[0]], radius, encoding)).toEqual({
        firstTime: 0.625,
        closestTime: 0.75,
        minimumDistance: 0,
        duration: 0.25
      });
    }
    expect(getExtremeEncounterOracle(stationary.tracks, stationary.radius, encoding)).toEqual({
      firstTime: clock,
      closestTime: clock,
      minimumDistance: 0,
      duration: 1
    });
    expect(getExtremeEncounterOracle(gap.tracks, gap.radius, encoding)).toBeNull();
    expect(getExtremeEncounterOracle([gap.tracks[1], gap.tracks[0]], gap.radius, encoding)).toBeNull();
    expect(getExtremeEncounterOracle(late.tracks, late.radius, encoding)).toEqual({
      firstTime: clock + 4,
      closestTime: clock + 4,
      minimumDistance: 0,
      duration: 8
    });
  }
});

it('distinguishes translated misses from clipped hits using a rational half-unit displacement', () => {
  for (const fixture of clockIntervalFixtures.slice(5, 9)) {
    const actual = getExtremeEncounterOracle(fixture.tracks, fixture.radius, 'float32');
    if (fixture.radius === 0.25) {
      expect(actual).toBeNull();
    } else {
      expect(actual).toEqual({firstTime: 0, closestTime: 0, minimumDistance: 0.5, duration: 0.5});
    }
  }
});

it('derives chord widths independently at huge and microscopic scales', () => {
  const byName = (prefix: string) =>
    circleIntervalFixtures
      .filter(fixture => fixture.name.startsWith(prefix))
      .map(fixture => getExtremeEncounterOracle(fixture.tracks, fixture.radius, 'float32'));
  expect(byName('01').map(hit => hit?.duration)).toEqual([2, 2, 2]);
  expect(byName('03').map(hit => hit?.closestTime)).toEqual([1, 2 ** 105]);
  expect(byName('04').map(hit => hit?.duration)).toEqual([2 ** 104, 2 ** 104]);
  const [axis, diagonal, centreChord] = byName('08');
  expect((axis?.duration ?? 0) / 2 ** -61).toBeCloseTo(Math.sqrt(3), 12);
  expect((diagonal?.duration ?? 0) / 2 ** -61).toBeCloseTo(Math.sqrt(7) / 2, 12);
  expect(centreChord?.duration).toBe(2 ** -60);
  const [centre, miss] = byName('09');
  expect((centre?.duration ?? 0) / 2 ** -120).toBeCloseTo(Math.SQRT2, 12);
  expect(miss).toBeNull();
  expect(byName('11')).toEqual([{firstTime: 127, closestTime: 128, minimumDistance: 0, duration: 2}]);
  expect(byName('12')).toEqual([{firstTime: 8192, closestTime: 8192, minimumDistance: 1, duration: 0}, null]);
  expect(byName('13')).toEqual([{firstTime: 8191, closestTime: 8191.5, minimumDistance: 0.5, duration: 0.5}]);
  const [outside, nearTangent, inside] = byName('14');
  expect(outside).toBeNull();
  expect(nearTangent).toBeNull();
  expect(inside?.duration).toBeCloseTo(2, 6);
  const [movingMiss, movingHit] = byName('15');
  expect(movingMiss).toBeNull();
  expect(movingHit?.duration).toBeCloseTo(3, 6);
  const clipped = clockIntervalFixtures[clockIntervalFixtures.length - 1];
  const clippedHit = getExtremeEncounterOracle(clipped.tracks, clipped.radius, 'words');
  expect(clippedHit?.duration).toBeCloseTo(Math.sqrt(8 / 9), 6);
});

it('keeps visits and first passage when the residence fraction alone would underflow', () => {
  for (const {track, radius} of recursionIntervalFixtures.slice(0, 4)) {
    expect(getExtremeRecursionOracle(track, radius)).toEqual({
      revisits: 1,
      residence: 3 * radius,
      passage: radius,
      censored: 0
    });
  }
  const [miss, tangent] = recursionIntervalFixtures.slice(4, 6);
  expect(getExtremeRecursionOracle(miss.track, miss.radius)).toEqual({
    revisits: 0,
    residence: 1,
    passage: 1,
    censored: 0
  });
  expect(getExtremeRecursionOracle(tangent.track, tangent.radius)).toEqual({
    revisits: 1,
    residence: 2,
    passage: 2,
    censored: 0
  });
  expect(recursionIntervalFixtures.slice(6).map(fixture =>
    getExtremeRecursionOracle(fixture.track, fixture.radius).revisits
  )).toEqual([0, 0, 1]);
});

it('rounds the oracle entry directly from integer units above a float32 midpoint', () => {
  const {tracks, radius} = publicationMidpointFixture;
  const binary64 = getExtremeEncounterOracle(tracks, radius, 'float32');
  const published = getExtremeEncounterOracle(tracks, radius, 'float32', 'float32');
  expect(binary64?.firstTime).toBe(2 ** 25 + 2);
  expect(Math.fround(binary64?.firstTime ?? NaN)).toBe(2 ** 25);
  expect(published?.firstTime).toBe(2 ** 25 + 4);
});

it('specifies the exact answers for tied entry rounding and a wide endpoint residual', () => {
  expect(getExtremeEncounterOracle(
    tiedEntryPrecisionFixture.tracks, tiedEntryPrecisionFixture.radius, 'words', 'float32'
  )?.duration).toBe(2 ** 24 + 2);
  expect(getExtremeEncounterOracle(
    wideEndpointResidualFixture.tracks, wideEndpointResidualFixture.radius, 'float32'
  )).toBeNull();
});

it.skip('CPU recursion retains the two-radius return width in TRAJ-EXTREME-10', () => {
  const extent = 2 ** 100;
  const radius = 2 ** -61;
  const track = horizontalTrack([0, extent, -extent], [0, extent, 3 * extent]);
  const result = computeTrajectoryRecursionsOnCPU({
    positions: Float32Array.from(track.positions.flat()),
    timestamps: Float32Array.from(track.times),
    trackOffsets: Uint32Array.of(0, 3),
    radii: Float32Array.of(radius)
  });
  expect(result.residenceTimes[0]).toBe(getExtremeRecursionOracle(track, radius).residence);
});
