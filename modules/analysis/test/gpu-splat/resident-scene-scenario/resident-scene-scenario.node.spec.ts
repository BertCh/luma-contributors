// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getNullTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {createResidentSceneScenario} from '../../../../../examples/splat/analysis-lab/resident-scene-scenario/resident-scene-scenario';
import {
  makeSceneSplats,
  resolveSceneScenarioOptions
} from '../../../../../examples/splat/analysis-lab/resident-scene-scenario/scene-parameters';
import {
  computeDepthComparison,
  computeSceneScenarioReference,
  GROUND_ELEVATIONS
} from './scene-scenario-oracle';

it.each([0, 8, 1.5, NaN])('refuses pairCapacity %s before allocating', async pairCapacity => {
  const device = await getNullTestDevice();
  expect(() => createResidentSceneScenario(device, {pairCapacity})).toThrow(
    'resident-scene-scenario pairCapacity must be an integer in [1, 7]'
  );
});

it.each([-1, 5, 0.5, NaN])('refuses maximumIterations %s', async maximumIterations => {
  const device = await getNullTestDevice();
  expect(() => createResidentSceneScenario(device, {maximumIterations})).toThrow(
    'resident-scene-scenario maximumIterations must be an integer in [0, 4]'
  );
});

it('requires WebGPU for valid settings', async () => {
  const device = await getNullTestDevice();
  expect(() => createResidentSceneScenario(device, {})).toThrow(
    'resident-scene-scenario device must be WebGPU'
  );
});

it('uses a full one-tile budget by default and allows a zero camera budget', () => {
  expect(resolveSceneScenarioOptions({})).toEqual({pairCapacity: 7, maximumIterations: 4});
  expect(resolveSceneScenarioOptions({pairCapacity: 1, maximumIterations: 0})).toEqual({
    pairCapacity: 1,
    maximumIterations: 0
  });
});

it('places ground in north-up row order with a separate partially transparent roof', () => {
  const {positions, opacities} = makeSceneSplats();
  expect(Array.from(positions)).toEqual([
    0.5,
    1.5,
    GROUND_ELEVATIONS[0],
    1.5,
    1.5,
    GROUND_ELEVATIONS[1],
    2.5,
    1.5,
    GROUND_ELEVATIONS[2],
    0.5,
    0.5,
    GROUND_ELEVATIONS[3],
    1.5,
    0.5,
    GROUND_ELEVATIONS[4],
    2.5,
    0.5,
    GROUND_ELEVATIONS[5],
    1.5,
    1.5,
    3.5
  ]);
  expect(Array.from(opacities)).toEqual([1, 1, 1, 1, 1, 1, 0.75]);
});

it('conserves closed storage, moves wet state downhill and sees rain over half the sampled facet', () => {
  const baseline = computeSceneScenarioReference(0);
  const rainfall = computeSceneScenarioReference(0.5);
  expect(baseline.initialStorage).toBe(0.75);
  expect(rainfall.rainIn).toBe(0.375);
  expect(rainfall.stored).toBe(1.125);
  expect(baseline.depth[0]).toBeCloseTo(0.1393701171875, 12);
  expect(baseline.depth[5]).toBeCloseTo(0.1106298828125, 12);
  expect(baseline.depth.reduce((total, value) => total + value, 0)).toBeCloseTo(0.75, 12);
  expect(baseline.surfaceHeightOffset[1]).toBe(1);
  expect(rainfall.surfaceHeightOffset[1]).toBe(1);
  expect(baseline.cameraDepth).toBeCloseTo(4.99760498046875, 12);
  expect(baseline.cameraDepth - rainfall.cameraDepth).toBeCloseTo(1 / 32, 12);
  const comparison = computeDepthComparison(baseline.cameraDepth, rainfall.cameraDepth);
  expect(comparison.mean).toBe(4.98193359375);
  expect(comparison.variance).toBe(1 / 4096);
});

it('rounds exact half units toward the even moment index in either direction', () => {
  const lowerTie = 4 + 2 ** -13;
  expect(computeDepthComparison(lowerTie, 4)).toEqual({
    minimum: 4,
    maximum: lowerTie,
    mean: 4,
    variance: 0,
    standardDeviation: 0
  });
  const upperTie = 4 + 3 * 2 ** -13;
  expect(computeDepthComparison(upperTie, 4)).toEqual({
    minimum: 4,
    maximum: upperTie,
    mean: 4 + 2 ** -12,
    variance: 2 ** -24,
    standardDeviation: 2 ** -12
  });
});
