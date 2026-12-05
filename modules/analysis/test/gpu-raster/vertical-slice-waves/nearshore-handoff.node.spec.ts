// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {
  computeVerticalSliceWavesOnCPU,
  CPUVerticalSliceModel
} from '../../../src/raster-analysis/vertical-slice-waves/cpu-vertical-slice-waves';
import {
  PARTICLE,
  WATER_DENSITY
} from '../../../src/raster-analysis/vertical-slice-waves/vertical-slice-initial-state';
import {WAVE_GRAVITY} from '../../../src/raster-analysis/wave-refraction/wave-dispersion';
import {measureBoundary} from './inlet-fixture';
import {makeFlume, measureBudget, measureSurface} from './slice-fixtures';

it('lifts an offset-datum nearshore line to depth-normalized Airy u and quadrature w', () => {
  const props = makeFlume(2);
  props.waterLevel = 13;
  props.floorElevation = 12;
  props.bedElevation = Float32Array.of(12, 12, 12);
  props.surfaceElevation = Float32Array.of(0, 0, 0);
  props.meanVelocity = Float32Array.of(0, 0.5, 1);
  props.waveNumber = 1.5;
  const {particles} = computeVerticalSliceWavesOnCPU(props, 0);
  let maximum = 0;
  let quadratureError = 0;
  const layers = 20;
  for (let start = 0; start < particles.length; start += layers * PARTICLE.stride) {
    const mean = particles[start + PARTICLE.x] / 2;
    let integrated = 0;
    for (let layer = 0; layer < layers; layer++) {
      const row = start + layer * PARTICLE.stride;
      const y = particles[row + PARTICLE.z] - 12;
      const horizontal = (mean * 1.5 * Math.cosh(1.5 * y)) / Math.sinh(1.5);
      const vertical = (-0.5 * Math.sinh(1.5 * y)) / Math.sinh(1.5);
      maximum = Math.max(
        maximum,
        Math.abs(horizontal - particles[row + PARTICLE.velocityX]),
        Math.abs(vertical - particles[row + PARTICLE.velocityZ])
      );
      integrated += particles[row + PARTICLE.velocityX] / layers;
    }
    quadratureError = Math.max(quadratureError, Math.abs(integrated - mean));
  }
  process.stdout.write(`Airy handoff ${JSON.stringify({maximum, quadratureError})}\n`);
  expect(maximum).toBeLessThan(1e-12);
  expect(quadratureError).toBeLessThan(5e-4);
});

it('accounts for the measured inlet discharge and exported mass and momentum', () => {
  const props = makeFlume(2, 1, 0.1, 0.5);
  props.meanVelocity.fill(0.5);
  props.inlet = {
    sampleSeconds: 1,
    meanVelocity: Float32Array.of(0.5),
    surfaceElevation: Float32Array.of(0)
  };
  props.openOutlet = true;
  const model = new CPUVerticalSliceModel(props);
  const before = measureBudget(model);
  model.advance(Math.ceil(0.65 / model.timeStep));
  const after = measureBudget(model);
  const budget = model.budget;
  const expectedMass = 0.5 * props.waterLevel * model.time * WATER_DENSITY;
  const massResidual =
    (after.mass - before.mass - budget.addedMass + budget.removedMass) / before.mass;
  const horizontal =
    (after.momentumX - before.momentumX - budget.fluxMomentumX - budget.boundaryImpulseX) /
    before.mass;
  const vertical =
    (after.momentumZ -
      before.momentumZ -
      budget.fluxMomentumZ -
      budget.boundaryImpulseZ -
      budget.gravityImpulseZ) /
    before.mass;
  process.stdout.write(
    `open budget ${JSON.stringify({massResidual, horizontal, vertical, added: budget.addedMass, removed: budget.removedMass, expectedMass})}\n`
  );
  expect(budget.removedMass).toBeGreaterThan(0);
  // Unreleased water < one half-cell slab, plus <1% compressibility.
  expect(Math.abs(budget.addedMass - expectedMass)).toBeLessThan(
    (WATER_DENSITY * 0.5 * props.cellSize) / 2 + 0.01 * expectedMass
  );
  expect(Math.abs(massResidual)).toBeLessThan(1e-12);
  expect(Math.max(Math.abs(horizontal), Math.abs(vertical))).toBeLessThan(1e-9);
});

it('carries a seaward pulse to an interior gauge before any return from the wall', () => {
  const props = makeFlume(6, 1, 0.1, 0.5);
  const celerity = Math.sqrt(WAVE_GRAVITY * props.waterLevel);
  const interval = 0.01;
  const amplitude = 0.04;
  const duration = 2;
  const samples = Float64Array.from(
    {length: 201},
    (_, i) => amplitude * Math.sin((Math.PI * i * interval) / duration) ** 2
  );
  props.inlet = {
    sampleSeconds: interval,
    surfaceElevation: samples,
    meanVelocity: samples.map(value => (celerity * value) / props.waterLevel)
  };
  const model = new CPUVerticalSliceModel(props);
  const gaugeX = 2;
  const gauge = (current: CPUVerticalSliceModel) => {
    const {surfaceX, surfaceZ} = measureSurface(current, props.columns);
    let sum = 0;
    let count = 0;
    for (let column = 0; column < surfaceX.length; column++) {
      if (Math.abs(surfaceX[column] - gaugeX) <= props.cellSize) {
        sum += surfaceZ[column];
        count++;
      }
    }
    return sum / count;
  };
  const initial = gauge(model);
  let peak = 0;
  let peakTime = 0;
  while (model.time < 3.0) {
    model.advance(10);
    const elevation = gauge(model) - initial;
    if (elevation > peak) {
      peak = elevation;
      peakTime = model.time;
    }
  }
  const targetTime = duration / 2 + gaugeX / celerity;
  process.stdout.write(`pulse ${JSON.stringify({peak, amplitude, peakTime, targetTime})}\n`);
  expect(Math.abs(peak / amplitude - 1)).toBeLessThan(0.25);
  expect(Math.abs(peakTime - targetTime)).toBeLessThan(0.25);
});

it('rejects missing transect samples, invalid capacities and invalid forcing with named limits', () => {
  const props = makeFlume();
  expect(() =>
    computeVerticalSliceWavesOnCPU({...props, surfaceElevation: Float64Array.of(0)}, 0)
  ).toThrow(/^vertical-slice-waves bedElevation/);
  props.meanVelocity[2] = NaN;
  expect(() => new CPUVerticalSliceModel(props)).toThrow(/^vertical-slice-waves meanVelocity/);
  expect(() => new CPUVerticalSliceModel({...props, rows: 2e6})).toThrow(
    /^vertical-slice-waves columns \* rows/
  );
  const forcing = {
    sampleSeconds: 1,
    meanVelocity: Float64Array.of(0),
    surfaceElevation: Float64Array.of(NaN)
  };
  expect(() => new CPUVerticalSliceModel({...makeFlume(), inlet: forcing})).toThrow(
    /^vertical-slice-waves inlet.surfaceElevation/
  );
});

it('accepts a head-only forcing and reduces long-wave reflection at the characteristic inlet', () => {
  const prescribed = measureBoundary('velocity');
  const characteristic = measureBoundary('characteristic');
  expect(prescribed.headOnlyPeak).toBe(0);
  expect(characteristic.headOnlyPeak).toBeGreaterThan(characteristic.restMaximum);
  expect(characteristic.amplitudeRatio).toBeLessThan(0.5 * prescribed.amplitudeRatio);
}, 120_000);
