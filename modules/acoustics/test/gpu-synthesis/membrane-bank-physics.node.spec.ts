// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import {createExcitationRecords} from '../../src/gpu-synthesis/excitation-records';
import {
  createMembraneBankReference,
  MembraneBankTwin
} from '../../src/gpu-synthesis/membrane-bank-cpu';
import {
  createMembraneBankParameters,
  isMembranePointActive
} from '../../src/gpu-synthesis/membrane-bank-parameters';

const SAMPLE_RATE = 48000;
const GRID_SIZE = 64;
const WAVE_SPEED = 100;
const LENGTH = ((GRID_SIZE + 1) * WAVE_SPEED) / (SAMPLE_RATE * 0.7);
const BLOCK_FRAMES = 8;
const SIGMA_ZERO = 4;

function measureShape(
  shape: (horizontal: number, vertical: number) => number,
  expectedFrequency: number,
  boundary: 'square' | 'circle'
) {
  const config = {
    gridSize: GRID_SIZE,
    blockFrames: BLOCK_FRAMES,
    membranes: [
      {length: LENGTH, tensionPerLength: 3500, arealDensity: 0.35, sigmaZero: SIGMA_ZERO, boundary}
    ]
  };
  const twin = new MembraneBankTwin(config);
  const planeSize = GRID_SIZE ** 2;
  const projectionWeights = new Float64Array(planeSize);
  const radiansPerFrame = (2 * Math.PI * expectedFrequency) / SAMPLE_RATE;
  const previousFactor = Math.cos(radiansPerFrame);
  const stepSine = Math.sin(radiansPerFrame * BLOCK_FRAMES);
  const stepCosine = Math.cos(radiansPerFrame * BLOCK_FRAMES);
  const undoStepDecay = Math.exp((SIGMA_ZERO * BLOCK_FRAMES) / SAMPLE_RATE);
  for (let point = 0; point < planeSize; point++) {
    if (!isMembranePointActive(GRID_SIZE, point, boundary === 'circle')) continue;
    const horizontal = ((point % GRID_SIZE) + 1) / (GRID_SIZE + 1);
    const vertical = (Math.floor(point / GRID_SIZE) + 1) / (GRID_SIZE + 1);
    const value = 0.001 * shape(horizontal, vertical);
    projectionWeights[point] = value;
    twin.displacement[point] = value;
    twin.displacement[point + planeSize] = value * previousFactor;
  }
  const records = createExcitationRecords(1);
  const output = new Float32Array(BLOCK_FRAMES);
  let previous = 0;
  const crossings: number[] = [];
  const crossingAmplitudes: number[] = [];
  for (let frame = BLOCK_FRAMES; frame <= 8000; frame += BLOCK_FRAMES) {
    twin.renderBlock(records, output);
    let projection = 0;
    for (let point = 0; point < planeSize; point++)
      projection += twin.displacement[point] * projectionWeights[point];
    if (previous < 0 && projection >= 0) {
      // Interpolate on a sinusoid because field snapshots are several samples apart.
      const quadrature = (projection * undoStepDecay - previous * stepCosine) / stepSine;
      const phase = Math.atan2(-previous, quadrature);
      const toCrossing = phase / radiansPerFrame;
      crossings.push(frame - BLOCK_FRAMES + toCrossing);
      crossingAmplitudes.push(
        Math.hypot(previous, quadrature) * Math.exp((-SIGMA_ZERO * toCrossing) / SAMPLE_RATE)
      );
    }
    previous = projection;
  }
  const last = crossings.length - 1;
  const seconds = (crossings[last] - crossings[1]) / SAMPLE_RATE;
  const frequency = (last - 1) / seconds;
  const decay = Math.log(crossingAmplitudes[1] / crossingAmplitudes[last]) / seconds;
  return {frequency, decay};
}

test('square membrane frequencies and decay follow the five-point dispersion relation', () => {
  const rows = [];
  for (const [horizontalMode, verticalMode] of [
    [1, 1],
    [1, 2],
    [2, 2]
  ]) {
    const analytic = (WAVE_SPEED / (2 * LENGTH)) * Math.hypot(horizontalMode, verticalMode);
    const eigenvalue =
      -4 *
      (Math.sin((horizontalMode * Math.PI) / (2 * (GRID_SIZE + 1))) ** 2 +
        Math.sin((verticalMode * Math.PI) / (2 * (GRID_SIZE + 1))) ** 2);
    const damped = SIGMA_ZERO / SAMPLE_RATE;
    const discrete =
      (Math.acos((1 + 0.5 * 0.7 ** 2 * eigenvalue) / Math.sqrt(1 - damped ** 2)) * SAMPLE_RATE) /
      (2 * Math.PI);
    const {frequency, decay} = measureShape(
      (horizontal, vertical) =>
        Math.sin(horizontalMode * Math.PI * horizontal) *
        Math.sin(verticalMode * Math.PI * vertical),
      discrete,
      'square'
    );
    const analyticCents = 1200 * Math.log2(frequency / analytic);
    const discreteCents = 1200 * Math.log2(frequency / discrete);
    rows.push({horizontalMode, verticalMode, analyticCents, discreteCents, decay});
    expect(Math.abs(discreteCents)).toBeLessThan(0.003);
    expect(Math.abs(analyticCents)).toBeLessThan(0.2);
    expect(Math.abs(decay / SIGMA_ZERO - 1)).toBeLessThan(0.05);
  }
  console.table(rows);
});

function bessel(order: number, argument: number): number {
  let term = order === 0 ? 1 : argument / 2;
  let sum = term;
  for (let index = 1; index <= 12; index++) {
    term *= -((argument / 2) ** 2) / (index * (index + order));
    sum += term;
  }
  return sum;
}

test('circular mask modes respect the measured staircase error at 64 squared', () => {
  const rows = [];
  for (const [order, root] of [
    [0, 2.4048255577],
    [1, 3.8317059702]
  ]) {
    const analytic = (WAVE_SPEED * root) / (Math.PI * LENGTH);
    const {frequency} = measureShape(
      (horizontal, vertical) => {
        const distance = Math.hypot(horizontal - 0.5, vertical - 0.5);
        const angularShape = order === 0 ? 1 : (horizontal - 0.5) / distance;
        return bessel(order, 2 * root * distance) * angularShape;
      },
      analytic,
      'circle'
    );
    const cents = 1200 * Math.log2(frequency / analytic);
    rows.push({order, analytic, frequency, cents});
    expect(Math.abs(cents)).toBeLessThan(17);
  }
  console.table(rows);
});

test('the backward velocity Laplacian consumes twice its coefficient in the stability budget', () => {
  const spacing = LENGTH / (GRID_SIZE + 1);
  const membrane = {length: LENGTH, tensionPerLength: 3500, arealDensity: 0.35};
  const sigmaForLoss = (loss: number) => (loss * spacing ** 2 * SAMPLE_RATE) / 2;
  expect(() =>
    createMembraneBankParameters({
      gridSize: GRID_SIZE,
      membranes: [{...membrane, sigmaOne: sigmaForLoss(0.004)}]
    })
  ).not.toThrow();
  expect(() =>
    createMembraneBankParameters({
      gridSize: GRID_SIZE,
      membranes: [{...membrane, sigmaOne: sigmaForLoss(0.006)}]
    })
  ).toThrow('wave + 2 × loss ≤ 0.5');
});

test.each([
  'square',
  'circle'
] as const)('compact-source pressure equals the change in volume velocity for a %s boundary', boundary => {
  const options = {
    gridSize: 9,
    blockFrames: 1,
    membranes: [
      {
        length: 0.1,
        tensionPerLength: 3500,
        arealDensity: 0.35,
        sigmaZero: 3,
        sigmaOne: 0.002,
        boundary
      }
    ]
  };
  const reference = createMembraneBankReference(options);
  const twin = new MembraneBankTwin(options);
  const pointCount = options.gridSize ** 2;
  const startingLevels = new Float64Array(pointCount * 2);
  for (let point = 0; point < pointCount; point++) {
    if (!isMembranePointActive(options.gridSize, point, boundary === 'circle')) continue;
    startingLevels[point] = Math.sin(point) * 0.0001;
    startingLevels[point + pointCount] = Math.cos(point) * 0.0001;
  }
  reference.displacement.set(startingLevels);
  twin.displacement.set(startingLevels);
  const records = createExcitationRecords(1);
  const pressure = new Float64Array(1);
  const twinPressure = new Float32Array(1);
  reference.renderBlock(records, pressure);
  twin.renderBlock(records, twinPressure);
  let changeInStep = 0;
  for (let point = 0; point < pointCount; point++) {
    changeInStep +=
      reference.displacement[point] -
      startingLevels[point] -
      (startingLevels[point] - startingLevels[point + pointCount]);
  }
  const spacing = options.membranes[0].length / (options.gridSize + 1);
  const expected = (1.2 / (2 * Math.PI)) * (spacing * SAMPLE_RATE) ** 2 * changeInStep;
  expect(pressure[0]).toBeCloseTo(expected, 11);
  expect(Math.abs(twinPressure[0] / expected - 1)).toBeLessThan(1e-6);
});
