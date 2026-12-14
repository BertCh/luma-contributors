// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import {
  createExcitationRecords,
  writeExcitationRecord
} from '../../src/gpu-synthesis/excitation-records';
import {
  getSynthesisArithmetic,
  getSynthesisPulseForce,
  StiffStringBankTwin
} from '../../src/gpu-synthesis/string-bank-cpu';
import {createStiffStringBankParameters} from '../../src/gpu-synthesis/string-bank-parameters';
import {
  computePartialDecayRate,
  computeStiffStringInharmonicity,
  computeStringPartialFrequency,
  createStringPhysicalProperties
} from '../../src/physical-synthesis/string-physics';

const SAMPLE_RATE = 48000;

function createSteelString(frequency: number) {
  return createStringPhysicalProperties({
    frequency,
    length: 0.65,
    diameter: 0.0005,
    material: 'steel'
  });
}

function measureMode(samples: Float32Array) {
  const crossings: number[] = [];
  const peaks: number[] = [];
  let peak = 0;
  for (let index = 1; index < samples.length; index++) {
    const before = samples[index - 1];
    const after = samples[index];
    peak = Math.max(peak, after);
    if (before <= 0 && after > 0) {
      crossings.push(index - 1 - before / (after - before));
      peaks.push(peak);
      peak = 0;
    }
  }
  const last = crossings.length - 1;
  const seconds = (crossings[last] - crossings[1]) / SAMPLE_RATE;
  return {
    frequency: (last - 1) / seconds,
    decay: (Math.log(peaks[2] / peaks[last]) * (last - 1)) / ((last - 2) * seconds)
  };
}

test('pinned steel partials follow discrete dispersion and physical decay', () => {
  const rows = [];
  const blockFrames = 24000;
  const records = createExcitationRecords(1);
  for (const fundamental of [110, 220, 440]) {
    const physical = createSteelString(fundamental);
    const config = {strings: [physical], blockFrames};
    const {models, stateStride} = createStiffStringBankParameters(config);
    const {intervals, wave, bend, loss, damping, inverseDenominator} = models[0];
    const twin = new StiffStringBankTwin(config);
    const output = new Float32Array(blockFrames);
    for (let partial = 1; partial <= 5; partial++) {
      const eigenvalue = -4 * Math.sin((Math.PI * partial) / (2 * intervals)) ** 2;
      const current =
        2 + ((wave + loss) * eigenvalue - bend * eigenvalue ** 2 - damping) * inverseDenominator;
      const previous = -1 + (damping - loss * eigenvalue) * inverseDenominator;
      const discrete =
        (Math.acos(current / (2 * Math.sqrt(-previous))) * SAMPLE_RATE) / (2 * Math.PI);
      const analytic = computeStringPartialFrequency(
        fundamental,
        computeStiffStringInharmonicity(physical),
        partial
      );
      const expectedDecay = computePartialDecayRate(physical, analytic);
      twin.reset();
      for (let point = 1; point < intervals; point++) {
        const shape = 0.0001 * Math.sin((Math.PI * partial * point) / intervals);
        twin.displacement[point] = shape;
        twin.displacement[stateStride + point] =
          shape * Math.cos((2 * Math.PI * discrete) / SAMPLE_RATE);
      }
      twin.renderBlock(records, output);
      const {frequency, decay} = measureMode(output);
      const analyticCents = 1200 * Math.log2(frequency / analytic);
      const discreteCents = 1200 * Math.log2(frequency / discrete);
      rows.push({fundamental, partial, analyticCents, discreteCents, decay, expectedDecay});
      expect(Math.abs(discreteCents)).toBeLessThan(0.005);
      // The spike's continuum bound was for fundamentals. Centered spatial dispersion
      // grows with partial number, even at the finest stable spacing.
      expect(Math.abs(analyticCents)).toBeLessThan(partial === 1 ? 0.1 : 1);
      expect(Math.abs(decay / expectedDecay - 1)).toBeLessThan(0.05);
    }
  }
  console.table(rows);
});

test('the string grid reserves float32 headroom at an exact Courant limit', () => {
  const physical = {
    length: 1,
    tension: (SAMPLE_RATE / 128) ** 2,
    linearDensity: 1,
    secondMomentOfArea: 0,
    youngsModulus: 0,
    frequencyIndependentDecayRate: 0,
    frequencyDependentDecayCoefficient: 0
  };
  const {intervals, wave} = createStiffStringBankParameters({strings: [physical]}).models[0];
  expect(intervals).toBe(127);
  expect(wave).toBeLessThan(1);
});

test('the reference and twin release a pluck on the same sample', () => {
  const records = createExcitationRecords(1);
  writeExcitationRecord(records, 0, {
    kind: 'pluck',
    elementIndex: 0,
    frameOffset: -1960,
    positionX: 0.61,
    amplitude: 2,
    duration: 0.041
  });
  for (const ArrayType of [Float32Array, Float64Array]) {
    const arithmetic = getSynthesisArithmetic(ArrayType);
    const timeStep = arithmetic.round(1 / SAMPLE_RATE);
    expect(getSynthesisPulseForce(records, 0, 7, timeStep, true, arithmetic)).toBeGreaterThan(1.99);
    expect(getSynthesisPulseForce(records, 0, 8, timeStep, true, arithmetic)).toBe(0);
  }
});

test('a slow point load produces the static reaction at the left bridge', () => {
  const physical = {...createSteelString(110), frequencyIndependentDecayRate: 12};
  const blockFrames = SAMPLE_RATE;
  const config = {strings: [physical], blockFrames};
  const {intervals} = createStiffStringBankParameters(config).models[0];
  const point = Math.round(intervals * 0.31);
  const positionX = point / intervals;
  const peakForce = 0.8;
  const records = createExcitationRecords(1);
  writeExcitationRecord(records, 0, {
    kind: 'strike',
    elementIndex: 0,
    frameOffset: -blockFrames,
    positionX,
    amplitude: peakForce,
    duration: 4,
    width: 0.5 / intervals
  });
  const output = new Float32Array(blockFrames);
  new StiffStringBankTwin(config).renderBlock(records, output);
  const expectedForce = peakForce * (1 - positionX);
  const relativeError = Math.abs(output[blockFrames - 1] / expectedForce - 1);
  console.log({bridgeStaticForce: output[blockFrames - 1], expectedForce, relativeError});
  expect(relativeError).toBeLessThan(0.01);
});

test('hammer impulse equals lost hammer momentum through rebound', () => {
  const hammer = {mass: 0.008, stiffness: 5e7, exponent: 2.5};
  const config = {strings: [{...createSteelString(220), hammer}], blockFrames: 1};
  const {stateStride} = createStiffStringBankParameters(config);
  const twin = new StiffStringBankTwin(config);
  const records = createExcitationRecords(1);
  const velocity = 2;
  writeExcitationRecord(records, 0, {
    kind: 'hammer',
    elementIndex: 0,
    frameOffset: 0,
    positionX: 0.25,
    amplitude: velocity
  });
  const output = new Float32Array(1);
  let impulse = 0;
  for (let frame = 0; frame < 1024; frame++) {
    twin.renderBlock(records, output);
    records[0] = -1;
    impulse += twin.displacement[2 * stateStride + 3] / SAMPLE_RATE;
  }
  const finalVelocity = twin.displacement[2 * stateStride + 2];
  console.log({
    hammerImpulse: impulse,
    hammerMomentumLoss: hammer.mass * (velocity - finalVelocity)
  });
  expect(finalVelocity).toBeLessThan(0);
  expect(impulse).toBeCloseTo(hammer.mass * (velocity - finalVelocity), 7);
});

test('the explicit cross-sectional second moment can replace a core diameter', () => {
  const {diameter, ...core} = createSteelString(220);
  const byDiameter = createStiffStringBankParameters({strings: [{...core, diameter}]});
  const byMoment = createStiffStringBankParameters({
    strings: [{...core, secondMomentOfArea: (Math.PI * diameter ** 4) / 64}]
  });
  expect(byMoment.values).toEqual(byDiameter.values);
  expect(() =>
    createStiffStringBankParameters({
      strings: [{...core, diameter, intervals: byDiameter.stateStride}]
    })
  ).toThrow('intervals (stability bound)');
});
