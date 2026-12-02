// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {
  createGPUReactionDiffusionInitialState,
  getGPUReactionDiffusionParameterValues
} from '../../../src/raster-analysis/reaction-diffusion/reaction-diffusion-parameters';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  createReactionDiffusionFixture,
  createSpotInitialState,
  SPOT_GRID,
  SPOT_SETTINGS,
  SPOT_STEP_COUNT
} from './reaction-diffusion-fixture';
import {measureSpots, stepReactionDiffusionReference} from './reaction-diffusion-oracle';

function expectState(actual: Float32Array, expected: Float32Array, tolerance: number): void {
  expect(actual.length).toBe(expected.length);
  let maximumError = 0;
  for (let component = 0; component < expected.length; component++) {
    if (Number.isNaN(expected[component])) {
      expect(actual[component], `masked component ${component}`).toBeNaN();
    } else {
      expect(Number.isFinite(actual[component]), `component ${component}`).toBe(true);
      maximumError = Math.max(maximumError, Math.abs(actual[component] - expected[component]));
    }
  }
  expect(maximumError).toBeLessThanOrEqual(tolerance);
}

it.each([
  'no-flux',
  'periodic'
] as const)('advances through odd and even persistent steps with %s boundaries, calibrated raster rates, and closed mask faces', async boundary => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const width = 5;
  const height = 3;
  const count = width * height;
  const initial = createGPUReactionDiffusionInitialState(width, height, [
    {column: 0, row: 0, radius: 1},
    {column: 1, row: 2, radius: 0}
  ]);
  const maskedCell = width + 2;
  const mask = new Uint32Array(count).fill(5);
  mask[maskedCell] = 0;
  const nanWord = 0x7fc12345;
  new Uint32Array(initial.buffer)[2 * maskedCell] = nanWord;
  initial[2 * maskedCell + 1] = -3;

  const feedRaw = Float32Array.from({length: count}, (_, cell) => (cell % width) / 16);
  feedRaw[maskedCell] = 99;
  const feed = Float32Array.from(feedRaw, raw => 0.125 * raw + 0.03125);
  const kill = Float32Array.from({length: count}, (_, cell) => 0.03125 * (1 + (cell % 3)));
  const killValidity = new Uint32Array(count).fill(7);
  killValidity[maskedCell] = 0;
  const settings = {timeStep: 0.75, diffusionU: 0.2, diffusionV: 0.06, feed: 0.8, kill: 0.8};
  const stepCount = 3;
  const grid = {
    width,
    height,
    affine: [0, -2, 1234, 1, 0, -5678] as const,
    pixelInterpretation: 'area' as const
  };
  const fixture = createReactionDiffusionFixture(device, {
    width,
    height,
    initial,
    settings,
    boundary,
    mask,
    stepCount,
    affine: grid.affine,
    rates: {
      feed: {values: feedRaw, noDataValue: 99, scale: 0.125, offset: 0.03125},
      kill: {values: kill, validity: killValidity}
    }
  });
  const reference = (start: Float32Array, timeStep: number) =>
    stepReactionDiffusionReference({
      ...settings,
      width,
      height,
      boundary,
      mask,
      columnSpacing: 1,
      rowSpacing: 2,
      initial: start,
      timeStep,
      feed,
      kill,
      killValidity,
      stepCount
    });
  try {
    const expected = reference(initial, settings.timeStep);
    fixture.submit();
    const first = await fixture.read();
    expectState(first.state, expected.state, 2e-6);
    expect(first.words[2 * maskedCell]).toBe(nanWord);
    expect(first.state[2 * maskedCell + 1]).toBe(-3);
    expect(first).toMatchObject({complete: 1, iterationCount: 3, invalidCount: 0});
    // Wrapping gives (4,0) a stronger, one-face connection to the initial perturbation.
    const farEdgeV = first.state[2 * (width - 1) + 1];
    if (boundary === 'periodic') expect(farEdgeV).toBeGreaterThan(0.01);
    else expect(farEdgeV).toBeLessThan(0.001);

    const timeStep = 0.5;
    fixture.setParameters(getGPUReactionDiffusionParameterValues({...settings, timeStep}, grid));
    fixture.submit();
    const second = await fixture.read();
    expectState(second.state, reference(expected.state, timeStep).state, 2e-6);
    expect(second.guardWords).toEqual(new Array(6).fill(0xdeadbeef));
    expect(second).toMatchObject({complete: 1, iterationCount: 3, invalidCount: 0});

    feedRaw[width] = 99;
    fixture.setFeed(feedRaw);
    fixture.submit();
    const refused = await fixture.read();
    expect(refused.words).toEqual(second.words);
    expect(refused).toMatchObject({complete: 0, iterationCount: 0, invalidCount: 1});

    // Restore the feed raster so only the finite, unmasked kill row's validity can refuse a run.
    feedRaw[width] = 0;
    fixture.setFeed(feedRaw);
    killValidity[width] = 0;
    fixture.setKillValidity(killValidity);
    fixture.submit();
    const invalidKill = await fixture.read();
    expect(invalidKill.words).toEqual(second.words);
    const expectedInvalidKill = reference(second.state, timeStep);
    expect(expectedInvalidKill).toMatchObject({complete: 0, iterationCount: 0, invalidCount: 1});
    expect(invalidKill).toMatchObject({
      complete: expectedInvalidKill.complete,
      iterationCount: expectedInvalidKill.iterationCount,
      invalidCount: expectedInvalidKill.invalidCount
    });
  } finally {
    fixture.destroy();
  }
});

it('rolls back across two workgroups and resets all status words on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const settings = {timeStep: 1, diffusionU: 0, diffusionV: 0, feed: 0, kill: 0};
  const width = 65;
  const failingCell = 64;
  const initial = Float32Array.from({length: 2 * width}, (_, word) =>
    word % 2 === 0 ? 0.75 : 0.25
  );
  initial.set([0.5, 0.8], 2 * failingCell);
  const stepCount = 3;
  const fixture = createReactionDiffusionFixture(device, {
    width,
    height: 1,
    initial,
    settings,
    stepCount
  });
  try {
    fixture.submit();
    const stopped = await fixture.read();
    expect(stopped).toMatchObject({complete: 0, iterationCount: 1, invalidCount: 0});
    const reference = stepReactionDiffusionReference({
      width,
      height: 1,
      initial,
      stepCount,
      ...settings
    });
    expectState(stopped.state, reference.state, 2e-6);
    expect(stopped.state[0]).toBe(0.703125);
    expect(stopped.state[1]).toBe(0.296875);
    expect(stopped.state[2 * failingCell]).toBeCloseTo(0.18, 6);
    expect(stopped.state[2 * failingCell + 1]).toBeCloseTo(1.12, 6);

    fixture.setState(Float32Array.of(NaN, -1, 1, 0));
    fixture.submit();
    const invalid = await fixture.read();
    expect(invalid).toMatchObject({complete: 0, iterationCount: 0, invalidCount: 1});
    expect(invalid.state[0]).toBeNaN();
    expect(invalid.state[1]).toBe(-1);

    const outsideEnvelope = createGPUReactionDiffusionInitialState(width, 1);
    outsideEnvelope[0] = 2 ** 121;
    fixture.setState(outsideEnvelope);
    fixture.submit();
    const outOfRange = await fixture.read();
    expect(outOfRange).toMatchObject({complete: 0, iterationCount: 0, invalidCount: 1});
    expect(outOfRange.state).toEqual(outsideEnvelope);

    const steady = createGPUReactionDiffusionInitialState(width, 1);
    fixture.setState(steady);
    for (const [slot, value, change] of [
      [0, 0, {timeStep: 0}],
      [4, NaN, {kill: NaN}]
    ] as const) {
      const packet = getGPUReactionDiffusionParameterValues(settings);
      packet[slot] = value;
      fixture.setParameters(packet);
      fixture.submit();
      const invalidSettings = await fixture.read();
      const expected = stepReactionDiffusionReference({
        width,
        height: 1,
        initial: steady,
        stepCount,
        ...settings,
        ...change
      });
      expect(expected).toMatchObject({complete: 0, iterationCount: 0, invalidCount: 0});
      expect(invalidSettings).toMatchObject(expected);
    }

    fixture.setParameters(getGPUReactionDiffusionParameterValues(settings));
    fixture.submit();
    const recovered = await fixture.read();
    expect(recovered).toMatchObject({complete: 1, iterationCount: 3, invalidCount: 0});
    expect(recovered.state).toEqual(steady);
  } finally {
    fixture.destroy();
  }
});

it('preserves small neighbor contributions at the accepted diffusion limit', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const settings = {timeStep: 1, diffusionU: 0.25, diffusionV: 0, feed: 0, kill: 0};
  const initial = Float32Array.from({length: 18}, (_, word) => (word % 2 === 0 ? 2 ** -26 : 0));
  initial.set([1, 2 ** -14], 8);
  const fixture = createReactionDiffusionFixture(device, {
    width: 3,
    height: 3,
    initial,
    stepCount: 1,
    settings
  });
  try {
    fixture.submit();
    const actual = await fixture.read();
    expect(actual).toMatchObject({complete: 1, iterationCount: 1, invalidCount: 0});
    expect(actual.state[8]).toBe(3 * 2 ** -28);
  } finally {
    fixture.destroy();
  }
});

it.each([
  {
    label: 'recovers a valid product after intermediate underflow',
    timeStep: 2 ** -100,
    start: [2 ** -100, 2 ** 50],
    expectedU: 0,
    complete: 1
  },
  {
    label: 'rejects a negative update after intermediate underflow',
    timeStep: 2 ** -100,
    start: [2 ** -60, 2 ** 80],
    expectedU: 2 ** -60,
    complete: 0
  },
  {
    label: 'rejects an overflowing transfer before float32 evaluation',
    timeStep: 1,
    start: [1, 2 ** 80],
    expectedU: 1,
    complete: 0
  }
])('$label', async ({timeStep, start, expectedU, complete}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const settings = {timeStep, diffusionU: 0, diffusionV: 0, feed: 0, kill: 0};
  const initial = Float32Array.from(start);
  const fixture = createReactionDiffusionFixture(device, {
    width: 1,
    height: 1,
    initial,
    stepCount: 1,
    settings
  });
  try {
    fixture.submit();
    const actual = await fixture.read();
    expect(actual).toMatchObject({complete, iterationCount: complete, invalidCount: 0});
    expect(actual.state[0]).toBe(expectedU);
    expect(actual.state[1]).toBe(start[1]);
  } finally {
    fixture.destroy();
  }
});

it.each([
  {start: [2 ** 30, 2 ** -16], feed: 1, kill: 0, expected: [0.75, 0.25]},
  {start: [1, 2 ** -30], feed: 0, kill: 1, expected: [1, 2 ** -60]}
])('preserves surviving concentrations after Euler loss cancellation ($start)', async ({
  start,
  feed,
  kill,
  expected
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createReactionDiffusionFixture(device, {
    width: 1,
    height: 1,
    initial: Float32Array.from(start),
    settings: {timeStep: 1, diffusionU: 0, diffusionV: 0, feed, kill},
    stepCount: 1
  });
  try {
    fixture.submit();
    expect(await fixture.read()).toMatchObject({
      state: Float32Array.from(expected),
      complete: 1,
      iterationCount: 1,
      invalidCount: 0
    });
  } finally {
    fixture.destroy();
  }
});

it('preserves inflow and reaction sources when diffusion and feed exhaust the center weight', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const width = 2;
  const height = 1;
  const initial = Float32Array.of(2 ** 30, 2 ** -16, 4, 0);
  const settings = {timeStep: 1, diffusionU: 0.25, diffusionV: 0, feed: 0.75, kill: 0};
  const stepCount = 1;
  const expected = {
    state: Float32Array.of(1.5, 0.25 + 2 ** -18, 2 ** 28, 0),
    complete: 1,
    iterationCount: 1,
    invalidCount: 0
  };
  const fixture = createReactionDiffusionFixture(device, {
    width,
    height,
    initial,
    settings,
    stepCount
  });
  try {
    expect(
      stepReactionDiffusionReference({width, height, initial, ...settings, stepCount})
    ).toMatchObject(expected);
    fixture.submit();
    expect(await fixture.read()).toMatchObject(expected);
  } finally {
    fixture.destroy();
  }
});

it('preserves a normal neighbor contribution from a diffusion weight below float32 range', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createReactionDiffusionFixture(device, {
    width: 2,
    height: 1,
    initial: Float32Array.of(0, 0, 2 ** 120, 0),
    settings: {timeStep: 2 ** -100, diffusionU: 2 ** -60, diffusionV: 0, feed: 0, kill: 0},
    stepCount: 1
  });
  try {
    fixture.submit();
    expect(await fixture.read()).toMatchObject({
      state: Float32Array.of(2 ** -40, 0, 2 ** 120, 0),
      complete: 1,
      iterationCount: 1,
      invalidCount: 0
    });
  } finally {
    fixture.destroy();
  }
});

it('updates diffusion from frame spacing and refuses finer spacing outside its envelope', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const width = 3;
  const height = 1;
  const settings = {timeStep: 1, diffusionU: 0.25, diffusionV: 0, feed: 0, kill: 0};
  const initial = Float32Array.of(1, 0, 0, 0, 0, 0);
  const fixture = createReactionDiffusionFixture(device, {
    width,
    height,
    initial,
    settings,
    stepCount: 1
  });
  try {
    fixture.submit();
    const first = await fixture.read();
    expect(first).toMatchObject({complete: 1, iterationCount: 1, invalidCount: 0});
    expect(first.state).toEqual(Float32Array.of(0.75, 0, 0.25, 0, 0, 0));

    const coarseGrid = {
      width,
      height,
      affine: [2, 0, 0, 0, 1, 0] as const,
      pixelInterpretation: 'area' as const
    };
    fixture.setParameters(getGPUReactionDiffusionParameterValues(settings, coarseGrid));
    fixture.submit();
    const second = await fixture.read();
    expect(second).toMatchObject({complete: 1, iterationCount: 1, invalidCount: 0});
    expect(second.state).toEqual(Float32Array.of(0.71875, 0, 0.265625, 0, 0.015625, 0));

    const tooFine = {...coarseGrid, affine: [0.5, 0, 0, 0, 1, 0] as const};
    // The time step compensates for the smaller cells in the diffusion inequality, but the frame
    // is outside the construction envelope and must preserve the preceding state.
    fixture.setParameters(
      getGPUReactionDiffusionParameterValues({...settings, timeStep: 0.125}, tooFine)
    );
    fixture.submit();
    const refused = await fixture.read();
    expect(refused).toMatchObject({complete: 0, iterationCount: 0, invalidCount: 0});
    expect(refused.words).toEqual(second.words);
  } finally {
    fixture.destroy();
  }
});

it('validates a zero-step run without changing a nonsteady state', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const initial = createGPUReactionDiffusionInitialState(3, 1, [{column: 0, row: 0, radius: 0}]);
  const fixture = createReactionDiffusionFixture(device, {
    width: 3,
    height: 1,
    initial,
    settings: SPOT_SETTINGS,
    stepCount: 0
  });
  try {
    fixture.submit();
    const actual = await fixture.read();
    expect(actual).toMatchObject({complete: 1, iterationCount: 0, invalidCount: 0});
    expect(actual.state).toEqual(initial);

    const validWords = Uint32Array.of(0x80000000, 0x00000001, 0, 0x80000000, 0, 0);
    const invalidWords = Uint32Array.of(0x80000001, 0, 0, 0x80000001, 0, 0);
    for (const [words, invalidCount] of [
      [invalidWords, 2],
      [validWords, 0]
    ] as const) {
      fixture.setState(words);
      fixture.submit();
      expect(await fixture.read()).toMatchObject({
        words,
        complete: Number(invalidCount === 0),
        iterationCount: 0,
        invalidCount
      });
    }
  } finally {
    fixture.destroy();
  }
});

it('resolves a connected seed into spots after 300 periodic steps across two submissions', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const initial = createSpotInitialState();
  const {width, height} = SPOT_GRID;
  const fixture = createReactionDiffusionFixture(device, {
    ...SPOT_GRID,
    initial,
    stepCount: SPOT_STEP_COUNT / 2,
    settings: SPOT_SETTINGS,
    boundary: 'periodic'
  });
  try {
    fixture.submit();
    fixture.submit();
    const actual = await fixture.read();
    expect(actual).toMatchObject({complete: 1, iterationCount: 150, invalidCount: 0});
    const reference = stepReactionDiffusionReference({
      ...SPOT_GRID,
      ...SPOT_SETTINGS,
      initial,
      boundary: 'periodic',
      stepCount: SPOT_STEP_COUNT
    });
    expect(reference.complete).toBe(1);
    // This tolerance covers rounding across 300 f32 substeps and still resolves individual spots.
    expectState(actual.state, reference.state, 3e-4);
    const spots = measureSpots(actual.state, width, height);
    expect(spots.length).toBeGreaterThanOrEqual(3);
    expect(spots.length).toBeLessThanOrEqual(5);
    expect(spots.every(size => size >= 20 && size <= 55)).toBe(true);
  } finally {
    fixture.destroy();
  }
});
