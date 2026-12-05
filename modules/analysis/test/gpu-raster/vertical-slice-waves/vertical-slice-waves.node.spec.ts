// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {
  CPUVerticalSliceModel,
  getSlicePressure
} from '../../../src/raster-analysis/vertical-slice-waves/cpu-vertical-slice-waves';
import {
  PARTICLE,
  WATER_DENSITY
} from '../../../src/raster-analysis/vertical-slice-waves/vertical-slice-initial-state';
import {WAVE_GRAVITY} from '../../../src/raster-analysis/wave-refraction/wave-dispersion';
import {makeFlume, measureBudget, measureRecompression} from './slice-fixtures';

it.each([
  'retain',
  'reset'
] as const)('holds hydrostatic head, material positions and speed through 1000 acoustic steps (%s)', volumeHistory => {
  const props = makeFlume(2);
  props.volumeHistory = volumeHistory;
  const model = new CPUVerticalSliceModel(props);
  const {count, data} = model.particles;
  const initial = data.slice();
  let peakDrift = 0;
  let peakSpeed = 0;
  let worstPressureRms = 0;
  for (let sample = 0; sample < 20; sample++) {
    model.advance(50);
    let squared = 0;
    for (let particle = 0; particle < count; particle++) {
      const start = particle * PARTICLE.stride;
      peakDrift = Math.max(
        peakDrift,
        Math.hypot(
          data[start] - initial[start],
          data[start + PARTICLE.z] - initial[start + PARTICLE.z]
        )
      );
      peakSpeed = Math.max(
        peakSpeed,
        Math.hypot(data[start + PARTICLE.velocityX], data[start + PARTICLE.velocityZ])
      );
      const pressure = getSlicePressure(data[start + PARTICLE.volumeRatio], props.soundSpeed);
      const hydrostatic =
        WATER_DENSITY *
        props.soundSpeed ** 2 *
        Math.expm1(
          (WAVE_GRAVITY * (props.waterLevel - data[start + PARTICLE.z])) / props.soundSpeed ** 2
        );
      squared += (pressure - hydrostatic) ** 2;
    }
    worstPressureRms = Math.max(
      worstPressureRms,
      Math.sqrt(squared / count) / (WATER_DENSITY * WAVE_GRAVITY * props.waterLevel)
    );
  }
  process.stdout.write(
    `${JSON.stringify({volumeHistory, peakDrift, peakSpeed, worstPressureRms})}\n`
  );
  expect.soft(peakDrift).toBeLessThan(0.1 * props.cellSize);
  expect.soft(peakSpeed).toBeLessThan(0.02 * Math.sqrt(WAVE_GRAVITY * props.waterLevel));
  expect(worstPressureRms).toBeLessThan(0.02);
});

it('closes mass and both momentum budgets including bed, walls and gravity', () => {
  const props = makeFlume();
  props.meanVelocity.fill(0.35);
  const model = new CPUVerticalSliceModel(props);
  const before = measureBudget(model);
  model.advance(250);
  const after = measureBudget(model);
  const massError = Math.abs(after.mass - before.mass) / before.mass;
  const errorX = (after.momentumX - before.momentumX - model.budget.boundaryImpulseX) / before.mass;
  const errorZ =
    (after.momentumZ -
      before.momentumZ -
      model.budget.boundaryImpulseZ +
      before.mass * WAVE_GRAVITY * model.time) /
    before.mass;
  process.stdout.write(`${JSON.stringify({massError, errorX, errorZ})}\n`);
  expect(massError).toBeLessThan(1e-12);
  expect(Math.max(Math.abs(errorX), Math.abs(errorZ))).toBeLessThan(1e-9);
});

it('compares dry-bed front positions and speed with Ritter between dimensionless times three and five', () => {
  const depth = 0.5;
  const props = makeFlume(9, 1, 0.05, depth);
  props.soundSpeed = 23;
  // Two closely spaced samples on either side of the gate give an abrupt release at x=4 m.
  const samples = 9001;
  props.surfaceElevation = Float64Array.from({length: samples}, (_, index) =>
    index < 4000 ? 0 : -depth
  );
  props.bedElevation = new Float64Array(samples);
  props.meanVelocity = new Float64Array(samples);
  const model = new CPUVerticalSliceModel(props);
  const timeScale = Math.sqrt(depth / WAVE_GRAVITY);
  const ritter = 2 * Math.sqrt(WAVE_GRAVITY * depth);
  function getFront(time: number) {
    model.advance(Math.round((time - model.time) / model.timeStep));
    const {data, count} = model.particles;
    let front = 0;
    for (let particle = 0; particle < count; particle++)
      front = Math.max(front, data[particle * PARTICLE.stride + PARTICLE.x]);
    const expected = 4 + ritter * model.time;
    return {front, expected, lag: expected - front, time: model.time};
  }
  const first = getFront(3 * timeScale);
  const last = getFront(5 * timeScale);
  const speed = (last.front - first.front) / (last.time - first.time);
  process.stdout.write(
    `${JSON.stringify({first, last, speed, ritter, relativeError: speed / ritter - 1})}\n`
  );
  // Engineering allowance: the ideal zero-depth tip travels 2h in one
  // initial collapse time sqrt(h/g). Measure travel from the gate in metres.
  for (const sample of [first, last]) expect(Math.abs(sample.lag)).toBeLessThan(ritter * timeScale);
  expect(Math.abs(speed / ritter - 1)).toBeLessThan(0.2);
});

it.each([
  0,
  0.95,
  undefined
])('accounts for external impulses on the interpolated bed with FLIP fraction %s', flipFraction => {
  const props = makeFlume(2);
  props.flipFraction = flipFraction;
  props.particlesPerAxis = 3;
  props.timeStep = 0.0005;
  props.bedElevation = props.bedElevation.map((_, node) => 0.03 + (node * props.cellSize) / 15);
  props.meanVelocity.fill(0.2);
  const model = new CPUVerticalSliceModel(props);
  const before = measureBudget(model);
  model.advance(150);
  const after = measureBudget(model);
  expect(after.mass).toBe(before.mass);
  expect(
    Math.abs(after.momentumX - before.momentumX - model.budget.boundaryImpulseX) / before.mass
  ).toBeLessThan(1e-9);
  expect(
    Math.abs(
      after.momentumZ -
        before.momentumZ -
        model.budget.boundaryImpulseZ -
        model.budget.gravityImpulseZ
    ) / before.mass
  ).toBeLessThan(1e-9);
});

it('recompresses dilated material without pressure until its occupied support closes', () => {
  const kept = measureRecompression().trace;
  const clipped = measureRecompression('reset').trace;
  expect(kept[17].geometricRatio).toBeGreaterThan(1);
  expect(clipped[17].geometricRatio).toBeGreaterThan(1);
  expect(kept[17].ratio).toBeGreaterThan(1);
  expect(kept[17].pressure).toBe(0);
  expect(clipped[17].pressure).toBeGreaterThan(0);
  expect(kept[32].pressure).toBeGreaterThan(0);
});
