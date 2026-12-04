// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {computeTrajectoryRecursionsOnCPU} from '../../../src/gpu-spatial-analysis/trajectory-recursion/cpu-trajectory-recursions-operation';
import type {ClosestApproachTrack} from './closest-approach-oracle';
import {
  circleIntervalFixtures,
  clockIntervalFixtures,
  horizontalTrack,
  publicationMidpointFixture,
  recursionIntervalFixtures,
  recursionWidthClipFixtures,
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
    expect(
      getExtremeEncounterOracle([gap.tracks[1], gap.tracks[0]], gap.radius, encoding)
    ).toBeNull();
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
  expect(byName('11')).toEqual([
    {firstTime: 127, closestTime: 128, minimumDistance: 0, duration: 2}
  ]);
  expect(byName('12')).toEqual([
    {firstTime: 8192, closestTime: 8192, minimumDistance: 1, duration: 0},
    null
  ]);
  expect(byName('13')).toEqual([
    {firstTime: 8191, closestTime: 8191.5, minimumDistance: 0.5, duration: 0.5}
  ]);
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
  expect(
    recursionIntervalFixtures
      .slice(6)
      .map(fixture => getExtremeRecursionOracle(fixture.track, fixture.radius).revisits)
  ).toEqual([0, 0, 1]);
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
  expect(
    getExtremeEncounterOracle(
      tiedEntryPrecisionFixture.tracks,
      tiedEntryPrecisionFixture.radius,
      'words',
      'float32'
    )?.duration
  ).toBe(2 ** 24 + 2);
  expect(
    getExtremeEncounterOracle(
      wideEndpointResidualFixture.tracks,
      wideEndpointResidualFixture.radius,
      'float32'
    )
  ).toBeNull();
});

function computeTrackRecursions(track: ClosestApproachTrack, radius: number) {
  return computeTrajectoryRecursionsOnCPU({
    positions: Float32Array.from(track.positions.flat()),
    timestamps: Float32Array.from(track.times),
    trackOffsets: Uint32Array.of(0, track.times.length),
    radii: Float32Array.of(radius)
  });
}

it('CPU recursion retains the two-radius return width in TRAJ-EXTREME-10', () => {
  const extent = 2 ** 100;
  const radius = 2 ** -61;
  const track = horizontalTrack([0, extent, -extent], [0, extent, 3 * extent]);
  const result = computeTrackRecursions(track, radius);
  const expected = getExtremeRecursionOracle(track, radius);
  expect(expected).toEqual({revisits: 1, residence: 3 * radius, passage: radius, censored: 0});
  expect(result.revisits[0]).toBe(expected.revisits);
  expect(result.residenceTimes[0]).toBe(expected.residence);
  expect(result.firstPassageTimes[0]).toBe(expected.passage);
  expect(result.firstPassageCensored[0]).toBe(expected.censored);
  expect(result.candidateOverflow[0]).toBe(0);
});

it.each(recursionWidthClipFixtures)('CPU recursion clips the width when $name', ({
  track,
  radius,
  expectedResidence
}) => {
  const result = computeTrackRecursions(track, radius);
  const expected = getExtremeRecursionOracle(track, radius);
  expect(Math.fround(expected.residence)).toBe(Math.fround(expectedResidence));
  expect(result.residenceTimes[0]).toBe(Math.fround(expectedResidence));
  expect(result.revisits[0]).toBe(expected.revisits);
  expect(result.firstPassageTimes[0]).toBe(Math.fround(expected.passage));
  expect(result.firstPassageCensored[0]).toBe(expected.censored);
  expect(result.candidateOverflow[0]).toBe(0);
});

const offsetCrossingExtent = 2 ** 80;
const apparentTangentExtent = 2 ** 30;
const endpointResidual = 2 ** -80;
const recursionWidthLimits: {
  name: string;
  track: ClosestApproachTrack;
  expectedResidence: number;
}[] = [
  {
    name: 'an interior diagonal miss contributes zero on the return',
    track: {
      positions: [
        [0, 2],
        [offsetCrossingExtent, offsetCrossingExtent],
        [-offsetCrossingExtent, -offsetCrossingExtent]
      ],
      times: [0, offsetCrossingExtent, 3 * offsetCrossingExtent]
    },
    // The line y = x is sqrt(2) away from the focal fix. Only the outgoing segment contributes.
    expectedResidence: Math.SQRT1_2
  },
  {
    name: 'an apparent tangent contributes its narrow return crossing',
    track: {
      positions: [
        [0, 0],
        [apparentTangentExtent, 0],
        [0, 1]
      ],
      times: [0, 1, apparentTangentExtent]
    },
    // The return occupies 2 / (extent^2 + 1) of a duration of extent - 1.
    expectedResidence: 3 / apparentTangentExtent
  },
  {
    name: 'a clipped return retains the offset from the disc boundary',
    track: horizontalTrack(
      [endpointResidual, offsetCrossingExtent, 1],
      [0, 1, offsetCrossingExtent]
    ),
    // The final endpoint is endpointResidual inside the disc. Return speed is exactly one.
    expectedResidence: 2 * endpointResidual
  }
];

it('CPU recursion retains a genuine interior crossing offset from the focal fix', () => {
  const track: ClosestApproachTrack = {
    positions: [
      [0, 0],
      [offsetCrossingExtent, 0.5],
      [-offsetCrossingExtent, 0.5]
    ],
    times: [0, offsetCrossingExtent, 3 * offsetCrossingExtent]
  };
  // Unit speed to float32 precision. The return passes at height 1/2 and spans sqrt(3).
  const expected = Math.fround(1 + Math.sqrt(3));
  expect(Math.fround(getExtremeRecursionOracle(track, 1).residence)).toBe(expected);
  expect(computeTrackRecursions(track, 1).residenceTimes[0]).toBe(expected);
});

it.each(recursionWidthLimits)('integer oracle confirms $name', ({track, expectedResidence}) => {
  expect(Math.fround(getExtremeRecursionOracle(track, 1).residence)).toBe(
    Math.fround(expectedResidence)
  );
});

// These acceptance checks track the documented limits of float64 width recovery.
for (const {name, track, expectedResidence} of recursionWidthLimits) {
  it.fails(`CPU recursion at extreme scale: ${name}`, () => {
    expect(computeTrackRecursions(track, 1).residenceTimes[0]).toBe(Math.fround(expectedResidence));
  });
}
