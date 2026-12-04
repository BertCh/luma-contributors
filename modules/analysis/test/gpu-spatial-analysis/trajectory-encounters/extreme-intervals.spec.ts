// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {CPUTrajectoryRecursionsOperation} from '../../../src/gpu-spatial-analysis/trajectory-recursion/cpu-trajectory-recursions-operation';
import {GPUTrajectoryRecursionsOperation} from '../../../src/gpu-spatial-analysis/trajectory-recursion/gpu-trajectory-recursions-operation';
import {runOperationGraph} from '../../utils/mixed-execution-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {isClosestApproachInt64Gap} from './closest-approach-gap-oracle';
import {createClosestApproachHarness, runClosestApproach} from './closest-approach-harness';
import type {ClosestApproachTrack} from './closest-approach-oracle';
import {
  adjacentTangencyHeights,
  circleIntervalFixtures,
  clockIntervalFixtures,
  horizontalTrack,
  publicationMidpointFixture,
  recursionIntervalFixtures,
  recursionWidthClipFixtures,
  rescaledNearMissFixture,
  scaledOverlapClockFixture,
  tiedEntryPrecisionFixture,
  wideEndpointResidualFixture
} from './extreme-interval-fixtures';
import {getExtremeEncounterOracle, getExtremeRecursionOracle} from './extreme-interval-oracle';

async function runEncounter(
  device: Device,
  tracks: readonly [ClosestApproachTrack, ClosestApproachTrack],
  radius: number,
  encoding: 'float32' | 'words',
  maximumGap?: number
) {
  const result = await runClosestApproach(device, tracks, {
    distance: radius,
    cellSize: Math.max(1, radius, ...tracks.flatMap(track => track.positions.flat().map(Math.abs))),
    timeCellSize: Math.max(1, ...tracks.flatMap(track => track.times.map(Math.abs))),
    entryCapacity: 256,
    hitCapacity: 16,
    pairCapacity: 1,
    wordBase: encoding === 'words' ? 2n ** 60n : undefined,
    maximumGap
  });
  expect([
    result.overflow,
    result.entryOverflow,
    result.hitOverflow,
    result.candidateOverflow
  ]).toEqual([0, 0, 0, 0]);
  return result;
}

function expectRounded(value: number, expected: number) {
  const rounded = Math.fround(expected);
  expect(Number.isFinite(value)).toBe(true);
  if (rounded === 0) {
    expect(value).toBe(0);
  } else {
    // Relative to the actual magnitude, so a flushed tiny duration cannot pass.
    expect(Math.abs(value - rounded) / Math.abs(rounded)).toBeLessThanOrEqual(2e-6);
  }
}

it.each(clockIntervalFixtures)('$name in both track orders and encodings', async ({
  name,
  tracks,
  radius
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  for (const encoding of ['float32', 'words'] as const) {
    for (const order of [tracks, [tracks[1], tracks[0]] as const]) {
      const expected = getExtremeEncounterOracle(order, radius, encoding, 'float32');
      const result = await runEncounter(device, order, radius, encoding);
      const count = expected ? 1 : 0;
      expect([result.count, result.requiredCount]).toEqual([count, count]);
      if (!expected) continue;
      expect([result.ids[0], result.partners[0]]).toEqual([0, 1]);
      expectRounded(result.minimumDistances[0], expected.minimumDistance);
      const shortMovingCrossing = name.startsWith('05') || name.startsWith('06');
      if ((shortMovingCrossing && order !== tracks) || name.startsWith('16')) {
        expectRounded(result.firstTimes[0], expected.firstTime);
        expectRounded(result.closestTimes[0], expected.closestTime);
      } else {
        // A relative tolerance at 2^25 would hide the four-tick publication error.
        expect(result.firstTimes[0]).toBe(expected.firstTime);
        expect(result.closestTimes[0]).toBe(expected.closestTime);
      }
      if (shortMovingCrossing || name.startsWith('16')) {
        expectRounded(result.durations[0], expected.duration);
      } else {
        expect(result.durations[0]).toBe(expected.duration);
      }
    }
  }
});

it.each(circleIntervalFixtures)('$name against the integer quadratic', async ({tracks, radius}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  for (const order of [tracks, [tracks[1], tracks[0]] as const]) {
    const expected = getExtremeEncounterOracle(order, radius, 'float32');
    const result = await runEncounter(device, order, radius, 'float32');
    const count = expected ? 1 : 0;
    expect([result.count, result.requiredCount]).toEqual([count, count]);
    if (!expected) continue;
    expectRounded(result.minimumDistances[0], expected.minimumDistance);
    expectRounded(result.firstTimes[0], expected.firstTime);
    expectRounded(result.closestTimes[0], expected.closestTime);
    expectRounded(result.durations[0], expected.duration);
  }
});

function runRecursion(
  device: Device,
  track: ClosestApproachTrack,
  radius: number,
  Operation:
    | typeof GPUTrajectoryRecursionsOperation
    | typeof CPUTrajectoryRecursionsOperation = GPUTrajectoryRecursionsOperation
) {
  return runOperationGraph(device, {
    inputs: {
      positions: {format: 'float32x2', values: Float32Array.from(track.positions.flat())},
      timestamps: {format: 'float32', values: Float32Array.from(track.times)},
      trackOffsets: {format: 'uint32', values: Uint32Array.of(0, track.times.length)},
      radii: {format: 'float32', values: Float32Array.of(radius)}
    },
    operations: [
      new Operation({
        positions: 'positions',
        timestamps: 'timestamps',
        trackOffsets: 'trackOffsets',
        radii: 'radii',
        rowCount: track.times.length,
        radiusCount: 1,
        timestampFormat: 'float32',
        output: {
          revisits: 'revisits',
          residenceTimes: 'residence',
          firstPassageTimes: 'passage',
          firstPassageCensored: 'censored',
          status: {candidateOverflow: 'candidateOverflow'}
        }
      })
    ],
    outputs: ['revisits', 'residence', 'passage', 'censored', 'candidateOverflow']
  });
}

it.each(recursionIntervalFixtures)('$name against the integer quadratic', async ({
  track,
  radius
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const result = await runRecursion(device, track, radius);
  for (let row = 0; row < track.times.length; row++) {
    const expected = getExtremeRecursionOracle(track, radius, row);
    expect(result['revisits'][row]).toBe(expected.revisits);
    expect(result['censored'][row]).toBe(expected.censored);
    expectRounded(result['residence'][row], expected.residence);
    expectRounded(result['passage'][row], expected.passage);
  }
});

it.each([
  recursionIntervalFixtures[0],
  recursionIntervalFixtures[3],
  ...recursionWidthClipFixtures
])('matches CPU and GPU recursion widths for $name', async ({track, radius}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const cpu = await runRecursion(device, track, radius, CPUTrajectoryRecursionsOperation);
  const gpu = await runRecursion(device, track, radius);
  expect(Array.from(cpu['candidateOverflow'])).toEqual([0]);
  expect(Array.from(gpu['candidateOverflow'])).toEqual([0]);
  for (let row = 0; row < track.times.length; row++) {
    const expected = getExtremeRecursionOracle(track, radius, row);
    for (const result of [cpu, gpu]) {
      expect(result['revisits'][row]).toBe(expected.revisits);
      expect(result['censored'][row]).toBe(expected.censored);
      expectRounded(result['residence'][row], expected.residence);
      expectRounded(result['passage'][row], expected.passage);
    }
  }
});

it.each([scaledOverlapClockFixture, rescaledNearMissFixture])('$name', async ({tracks, radius}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  for (const order of [tracks, [tracks[1], tracks[0]] as const]) {
    const expected = getExtremeEncounterOracle(order, radius, 'float32', 'float32');
    const result = await runEncounter(device, order, radius, 'float32');
    expect(result.count).toBe(expected ? 1 : 0);
    if (!expected) continue;
    expect([result.firstTimes[0], result.closestTimes[0], result.durations[0]]).toEqual([
      expected.firstTime,
      expected.closestTime,
      expected.duration
    ]);
  }
});

it('publishes five milliseconds of overlap in both Int64 track orders', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const start = 2 ** 24 + 1;
  const end = start + 5;
  const longTrack = horizontalTrack([0, 0], [0, end]);
  const shortTrack = horizontalTrack([0, 0], [start, end]);
  const epoch = 2n ** 60n;
  for (const [tracks, expectedFirst] of [
    [[longTrack, shortTrack], 2 ** 24],
    [[shortTrack, longTrack], 0]
  ] as const) {
    const result = await runClosestApproach(device, tracks, {
      distance: 1,
      cellSize: 1,
      timeCellSize: end,
      entryCapacity: 256,
      hitCapacity: 16,
      pairCapacity: 1,
      wordBase: epoch,
      temporalContext: {
        unit: 'millisecond',
        encoding: 'int64-words',
        epoch,
        axis: {kind: 'irregular'}
      }
    });
    expect(result.candidateOverflow).toBe(0);
    expect([
      result.count,
      result.firstTimes[0],
      result.closestTimes[0],
      result.durations[0]
    ]).toEqual([1, expectedFirst, expectedFirst, 5]);
  }
});

it.each([
  {height: 0, count: 1, residence: 2},
  {height: 2 ** -13, count: 0, residence: 1}
])('classifies stationary membership at x = 1 and height $height', async ({
  height,
  count,
  residence
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const encounter = await runEncounter(
    device,
    [horizontalTrack([0, 0], [0, 1]), horizontalTrack([1, 1], [0, 1], height)],
    1,
    'float32'
  );
  expect(encounter.count).toBe(count);
  if (count) {
    expect([encounter.minimumDistances[0], encounter.durations[0]]).toEqual([1, 1]);
  }

  const recursions = await runRecursion(
    device,
    {
      positions: [
        [0, 0],
        [1, height],
        [1, height]
      ],
      times: [0, 1, 2]
    },
    1
  );
  expect(recursions['residence'][0]).toBe(residence);
});

it.each(adjacentTangencyHeights)('resolves encounters and revisits at height %s', async height => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const chordWidth = height < 1 ? 2 * Math.sqrt((1 - height) * (1 + height)) : 0;
  const tracks = [
    horizontalTrack([0, 0], [0, 32]),
    horizontalTrack([16, -16], [0, 32], height)
  ] as const;
  const encounter = await runEncounter(device, tracks, 1, 'float32');
  expect(encounter.count).toBe(height <= 1 ? 1 : 0);
  if (height <= 1) {
    expectRounded(encounter.minimumDistances[0], height);
    expectRounded(encounter.durations[0], chordWidth);
  }
  const recursions = await runRecursion(
    device,
    {
      positions: [
        [0, 0],
        [0, 2],
        [16, height],
        [-16, height]
      ],
      times: [0, 2, 18, 50]
    },
    1
  );
  expect(recursions['revisits'][0]).toBe(height <= 1 ? 1 : 0);
  expectRounded(recursions['residence'][0], 1 + chordWidth);
  expect(recursions['passage'][0]).toBe(1);
  expect(recursions['censored'][0]).toBe(0);
});

it('reduces only the retained pair when later pairs overflow the output', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const track = horizontalTrack([0, 0], [0, 1]);
  const result = await runClosestApproach(device, [track, track, track], {
    distance: 1,
    cellSize: 1,
    timeCellSize: 1,
    entryCapacity: 64,
    hitCapacity: 16,
    pairCapacity: 1
  });
  expect([result.count, result.requiredCount, result.overflow, result.candidateOverflow]).toEqual([
    1, 3, 1, 0
  ]);
  expect([
    result.ids[0],
    result.partners[0],
    result.firstTimes[0],
    result.closestTimes[0],
    result.minimumDistances[0],
    result.durations[0]
  ]).toEqual([0, 1, 0, 0, 0, 1]);
});

it('sorts and reduces distinct recovered durations even when their entry words tie', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const base = 2 ** 25;
  const tracks = [
    horizontalTrack([0, 0, 0, 0], [0, base, base + 1, base + 4]),
    horizontalTrack([0, 0], [base, base + 4])
  ] as const;
  const result = await runEncounter(device, tracks, 1, 'words');
  expect([result.count, result.firstTimes[0], result.closestTimes[0], result.durations[0]]).toEqual(
    [1, base, base, 4]
  );
});

it.each([
  {name: 'admits an Int64 segment exactly equal to a large maximum gap', extraTick: 0, count: 1},
  {name: 'rejects an Int64 segment one tick above a large maximum gap', extraTick: 1, count: 0}
])('$name', async ({extraTick, count}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const gap = 2 ** 25;
  const end = gap + extraTick;
  const expectedCount = Number(!isClosestApproachInt64Gap(0n, BigInt(end), gap));
  expect(expectedCount).toBe(count);
  const result = await runEncounter(
    device,
    [horizontalTrack([0, 0], [0, end]), horizontalTrack([0, 0], [1, 2])],
    1,
    'words',
    gap
  );
  expect([result.count, result.requiredCount]).toEqual([expectedCount, expectedCount]);
  if (expectedCount) {
    // Both tracks are stationary together on exactly [1, 2].
    expect([
      result.ids[0],
      result.partners[0],
      result.firstTimes[0],
      result.closestTimes[0],
      result.minimumDistances[0],
      result.durations[0]
    ]).toEqual([0, 1, 1, 1, 0, 1]);
  }
});

it('reads a new Int64 maximum gap on each submission of the compiled graph', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const maximumGap = 2 ** 25;
  const end = maximumGap + 1;
  const harness = createClosestApproachHarness(
    device,
    [horizontalTrack([0, 0], [0, end]), horizontalTrack([0, 0], [1, 2])],
    {
      wordBase: 2n ** 60n,
      maximumGap,
      distance: 1,
      cellSize: 1,
      timeCellSize: maximumGap,
      entryCapacity: 64,
      hitCapacity: 16,
      pairCapacity: 1
    }
  );
  try {
    const counts: number[] = [];
    for (const limit of [maximumGap, 0, maximumGap, NaN, Infinity, -Infinity]) {
      const result = await harness.run(limit);
      const expectedCount = Number(!isClosestApproachInt64Gap(0n, BigInt(end), limit));
      expect([
        result.count,
        result.requiredCount,
        result.entryOverflow,
        result.hitOverflow,
        result.overflow,
        result.candidateOverflow
      ]).toEqual([expectedCount, expectedCount, 0, 0, 0, 0]);
      expect([result.ids[0], result.partners[0], result.durations[0]]).toEqual(
        expectedCount ? [0, 1, 1] : [0xffffffff, 0xffffffff, 0]
      );
      counts.push(result.count);
    }
    expect(counts).toEqual([0, 1, 0, 1, 1, 1]);
  } finally {
    harness.destroy();
  }
});

it.each([
  {extraTick: 0, expectedOverflow: 1},
  {extraTick: 1, expectedOverflow: 0}
])('reports the nanosecond grid overflow only at equality ($extraTick extra ticks)', async ({
  extraTick,
  expectedOverflow
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const wordBase = -(2n ** 60n) - 16n;
  const maximumGap = 2 ** 32 + 512;
  const end = maximumGap + extraTick;
  expect(isClosestApproachInt64Gap(wordBase, wordBase + BigInt(end), maximumGap)).toBe(
    extraTick === 1
  );
  const result = await runClosestApproach(
    device,
    [horizontalTrack([0, 0], [0, end]), horizontalTrack([0, 0], [1, 2])],
    {
      wordBase,
      temporalContext: {
        encoding: 'int64-words',
        unit: 'nanosecond',
        epoch: 'unix',
        axis: {kind: 'irregular'}
      },
      maximumGap,
      distance: 1,
      cellSize: 1,
      timeCellSize: 2 ** 20,
      entryCapacity: 64,
      hitCapacity: 16,
      pairCapacity: 1
    }
  );
  // Both cases produce zero hits. Only the admitted segment reaches the per-segment cell cap.
  expect([
    result.count,
    result.requiredCount,
    result.entryOverflow,
    result.hitOverflow,
    result.overflow,
    result.candidateOverflow
  ]).toEqual([0, 0, expectedOverflow, 0, 0, expectedOverflow]);
});

// These fixtures assert the desired behavior when the documented bounds are lifted.
it.skip(publicationMidpointFixture.name, async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {tracks, radius} = publicationMidpointFixture;
  const result = await runEncounter(device, tracks, radius, 'float32');
  expect(result.count).toBe(1);
  expect(result.firstTimes[0]).toBe(2 ** 25 + 4);
});

it.skip(tiedEntryPrecisionFixture.name, async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {tracks, radius} = tiedEntryPrecisionFixture;
  const result = await runEncounter(device, tracks, radius, 'words');
  expect(result.count).toBe(1);
  expect(result.durations[0]).toBe(2 ** 24 + 2);
});

it.skip(wideEndpointResidualFixture.name, async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {tracks, radius} = wideEndpointResidualFixture;
  const result = await runEncounter(device, tracks, radius, 'float32');
  expect(result.count).toBe(0);
});

it.each([
  'float32',
  'words'
] as const)('preserves ordinary GPU output words with a gap limit (%s)', async encoding => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const result = await runEncounter(
    device,
    [horizontalTrack([0, 0, 0], [0, 8, 24]), horizontalTrack([8, -8], [8, 24])],
    1,
    encoding,
    16
  );
  expect([result.count, result.requiredCount, result.ids[0], result.partners[0]]).toEqual([
    1, 1, 0, 1
  ]);
  expect([
    result.firstTimes[0],
    result.closestTimes[0],
    result.minimumDistances[0],
    result.durations[0]
  ]).toEqual([15, 16, 0, 2]);
});
