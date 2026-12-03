// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {
  estimateDynamicBrownianMotionVariance,
  estimateWindowedBrownianMotionVariance,
  type DynamicBrownianMotionVarianceOptions
} from '../../../src/gpu-spatial-analysis/trajectory-home-range/brownian-bridge-variance-estimation';
import {CHANGE_TRACK, scoreNineFixWindow} from './movement-oracle';

const SETTINGS = {windowSize: 9, margin: 3};
const NINE_FIX_TRACK = {
  x: CHANGE_TRACK.x.slice(0, 9),
  y: CHANGE_TRACK.y.slice(0, 9),
  times: CHANGE_TRACK.times.slice(0, 9)
};

it('splits the variance at the shared fix and averages only fully covered segments', () => {
  const firstWindow = scoreNineFixWindow(CHANGE_TRACK.x, 0);
  const secondWindow = scoreNineFixWindow(CHANGE_TRACK.x, 1);
  expect([firstWindow.changePoint, secondWindow.changePoint]).toEqual([4, 3]);
  const expected = [
    (firstWindow.before + secondWindow.after) / 2,
    (firstWindow.after + secondWindow.after) / 2,
    (firstWindow.after + secondWindow.after) / 2
  ];
  expect(expected).toEqual([6.875, 14.375, 14.375]);
  const result = estimateDynamicBrownianMotionVariance(CHANGE_TRACK, SETTINGS);
  expect(Array.from(result.windowChangePointRows)).toEqual([4, 3]);
  expect(Array.from(result.motionVariances)).toEqual([NaN, NaN, NaN, ...expected, NaN, NaN, NaN]);
  expect(Array.from(result.validity)).toEqual([0, 0, 0, 1, 1, 1, 0, 0, 0]);
  expect(result.status).toEqual({invalidCount: 0});
});

it('keeps a pooled fit when the variance gain fails BIC and preserves the ordinary estimator', () => {
  const x = [0, 1, 0, 1, 0, 1.5, 0, 1.5, 0];
  const track = {x, y: CHANGE_TRACK.y.slice(0, 9), times: CHANGE_TRACK.times.slice(0, 9)};
  const pooled = scoreNineFixWindow(x, 0);
  expect(pooled.changePoint).toBe(0xffffffff);
  const result = estimateDynamicBrownianMotionVariance(track, SETTINGS);
  expect(Array.from(result.windowChangePointRows)).toEqual([pooled.changePoint]);
  expect(Array.from(result.motionVariances)).toEqual([
    NaN,
    NaN,
    pooled.before,
    pooled.before,
    pooled.before,
    pooled.before,
    NaN,
    NaN
  ]);
  expect(Array.from(estimateWindowedBrownianMotionVariance(track, SETTINGS))).toEqual(
    Array<number>(8).fill(1.625)
  );
});

it('uses the fix-count BIC penalty and defaults to the largest admissible odd margin', () => {
  const track = {...NINE_FIX_TRACK, x: [0, 1, 0, 1, 0, 2, 0, 2, 0]};
  // The best split gains 8 log(1.25) on the deviance scale, between log(4) and log(9).
  const result = estimateDynamicBrownianMotionVariance(track, {windowSize: 9});
  expect(Array.from(result.windowChangePointRows)).toEqual([0xffffffff]);
  expect(Array.from(result.validity)).toEqual([0, 0, 1, 1, 1, 1, 0, 0]);
  expect(Array.from(result.motionVariances)).toEqual([NaN, NaN, 2.5, 2.5, 2.5, 2.5, NaN, NaN]);
  expect(result.status.invalidCount).toBe(0);
});

it('uses endpoint errors for dBBMM and keeps the historical held-out error for the ordinary fit', () => {
  const noisy = estimateDynamicBrownianMotionVariance(NINE_FIX_TRACK, {
    ...SETTINGS,
    locationError: 0.5
  });
  expect(Array.from(noisy.windowChangePointRows)).toEqual([4]);
  // Weight 1/2 and endpoint error variance 1/8 give motion variance residual^2 - 1/4.
  expect(noisy.motionVariances[2]).toBeCloseTo(0.75, 8);
  expect(noisy.motionVariances[4]).toBeCloseTo(15.75, 8);

  const track = {...NINE_FIX_TRACK, x: [0, 1, 0, 1, 0, 1, 0, 1, 0]};
  const settings = {...SETTINGS, locationError: [0, 0.5, 0, 0.5, 0, 0.5, 0, 0.5, 0]};
  const endpointOnly = estimateDynamicBrownianMotionVariance(track, settings);
  expect(Array.from(endpointOnly.motionVariances)).toEqual([NaN, NaN, 1, 1, 1, 1, NaN, NaN]);
  expect(endpointOnly.status.invalidCount).toBe(0);
  for (const variance of estimateWindowedBrownianMotionVariance(track, settings)) {
    expect(variance).toBeCloseTo(0.5, 8);
  }
});

it('withholds coverage when either model has unbounded likelihood or the initial sum overflows', () => {
  const scenarios = [
    // The pooled variance is finite, but at the middle split the first regime is singular.
    [0, 0, 0, 0, 0, 4, 0, 4, 0],
    Array<number>(9).fill(0),
    // Each squared residual is finite at about 1e308 but their sum overflows binary64.
    [0, 1e154, 0, 1e154, 0, 1e154, 0, 1e154, 0]
  ];
  for (const x of scenarios) {
    const result = estimateDynamicBrownianMotionVariance({...NINE_FIX_TRACK, x}, SETTINGS);
    expect(Array.from(result.windowChangePointRows)).toEqual([0xffffffff]);
    expect(Array.from(result.validity)).toEqual(Array<number>(8).fill(0));
    expect(Array.from(result.motionVariances)).toEqual(Array<number>(8).fill(NaN));
    expect(result.status.invalidCount).toBe(1);
  }
});

it('withholds undercovered segments when a window has an invalid step or is unavailable', () => {
  const times = [0, 0, ...CHANGE_TRACK.times.slice(2)];
  const invalid = estimateDynamicBrownianMotionVariance({...CHANGE_TRACK, times}, SETTINGS);
  expect(Array.from(invalid.windowChangePointRows)).toEqual([0xffffffff, 3]);
  expect(invalid.status.invalidCount).toBe(1);
  expect(Array.from(invalid.validity)).toEqual(Array<number>(9).fill(0));
  expect(Array.from(invalid.motionVariances)).toEqual(Array<number>(9).fill(NaN));

  const short = estimateDynamicBrownianMotionVariance(
    {x: [0, 1, 0], y: [0, 0, 0], times: [0, 1, 2]},
    SETTINGS
  );
  expect(short.windowChangePointRows).toHaveLength(0);
  expect(short.status.invalidCount).toBe(0);
  expect(Array.from(short.motionVariances)).toEqual([NaN, NaN]);
});

it('rejects shapes and settings with the named limits', () => {
  const cases: [DynamicBrownianMotionVarianceOptions, RegExp][] = [
    [{windowSize: 5}, /^dynamic-brownian-motion-variance windowSize.*\[7, 127\]/],
    [{windowSize: 129}, /^dynamic-brownian-motion-variance windowSize.*\[7, 127\]/],
    [{windowSize: 8}, /^dynamic-brownian-motion-variance windowSize must be odd/],
    [{...SETTINGS, margin: 2}, /^dynamic-brownian-motion-variance margin.*\[3, 4\]/],
    [{...SETTINGS, margin: 4}, /^dynamic-brownian-motion-variance margin must be odd/],
    [{...SETTINGS, margin: 5}, /^dynamic-brownian-motion-variance margin.*\[3, 4\]/],
    [{...SETTINGS, locationError: [0]}, /^dynamic-brownian-motion-variance locationError.*10 rows/]
  ];
  for (const [settings, message] of cases) {
    expect(() => estimateDynamicBrownianMotionVariance(CHANGE_TRACK, settings)).toThrow(message);
  }
  expect(() => estimateDynamicBrownianMotionVariance({...CHANGE_TRACK, x: []}, SETTINGS)).toThrow(
    /^dynamic-brownian-motion-variance track\.x.*10 rows/
  );
  expect(() => estimateDynamicBrownianMotionVariance({...CHANGE_TRACK, y: []}, SETTINGS)).toThrow(
    /^dynamic-brownian-motion-variance track\.y.*10 rows/
  );
});
