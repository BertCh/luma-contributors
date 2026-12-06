// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid/gpu-raster-grid';

const GRAVITY = 9.80665;

/** Independent linear dispersion root and energy transport speed at uniform depth. */
export function getAiryReference(period: number, depth: number) {
  const frequency = (2 * Math.PI) / period;
  let lower = 0;
  let upper = 2 * Math.max(frequency ** 2 / GRAVITY, frequency / Math.sqrt(GRAVITY * depth));
  for (let iteration = 0; iteration < 60; iteration++) {
    const middle = (lower + upper) / 2;
    if (GRAVITY * middle * Math.tanh(middle * depth) > frequency ** 2) upper = middle;
    else lower = middle;
  }
  const waveNumber = (lower + upper) / 2;
  const doubleDepth = 2 * waveNumber * depth;
  const groupSpeed = (frequency / (2 * waveNumber)) * (1 + doubleDepth / Math.sinh(doubleDepth));
  return {frequency, waveNumber, groupSpeed};
}

export function makePlaneSlopeCase() {
  const width = 600;
  const cellSize = 0.5;
  const grid = makeGPURasterMetadata({width, height: 2, cellSize});
  const offshore = 2;
  const onshore = 0.8;
  const period = 8;
  const periodSteps = 224;
  const cells = Uint32Array.of(104, 121, 406, 417);
  const sampleCapacity = 4 * periodSteps;
  const elevation = Float32Array.from(
    {length: 2 * width},
    (_, cell) =>
      -offshore + (offshore - onshore) * Math.max(0, Math.min(1, ((cell % width) - 200) / 175))
  );
  const options = {
    maximumDepth: 2.1,
    maximumComponentCount: 1,
    waveMakerSide: 'west' as const,
    solidSides: ['first-row', 'last-row'] as const,
    spongeWidth: 75
  };
  const forcing = {
    timeStep: period / periodSteps,
    steps: 20 * periodSteps,
    waveMakerDepth: offshore,
    rampDuration: 2 * period,
    componentCount: 1,
    components: Float32Array.of(0.002, period, 270, 0)
  };
  return {
    grid,
    elevation,
    options,
    forcing,
    gauges: {cells, sampleCapacity},
    period,
    periodSteps,
    offshore,
    onshore
  };
}

export function measurePlaneSlope(samples: ArrayLike<number>) {
  const {grid, gauges, period, periodSteps, offshore, onshore} = makePlaneSlopeCase();
  // demodulate cos(omega*t - k*x) with exp(+i*omega*t) so the forward spatial mode is exp(+i*k*x).
  const coefficients = Array.from(gauges.cells, (_, gauge) => {
    let real = 0;
    let imaginary = 0;
    for (let sample = 0; sample < gauges.sampleCapacity; sample++) {
      const phase = (2 * Math.PI * (sample + 1)) / periodSteps;
      const value = samples[sample * gauges.cells.length + gauge];
      real += value * Math.cos(phase);
      imaginary += value * Math.sin(phase);
    }
    return [(2 * real) / gauges.sampleCapacity, (2 * imaginary) / gauges.sampleCapacity];
  });
  const pair = (first: number, depth: number) => {
    const {waveNumber, groupSpeed} = getAiryReference(period, depth);
    const [realFirst, imaginaryFirst] = coefficients[first];
    const [realLast, imaginaryLast] = coefficients[first + 1];
    const phase = waveNumber * (gauges.cells[first + 1] - gauges.cells[first]) * grid.affine[0];
    const cosine = Math.cos(phase);
    const sine = Math.sin(phase);
    // C_last - C_first * exp(∓i*phase) = ±2i*sin(phase) times the corresponding mode.
    const forward =
      Math.hypot(
        realLast - (realFirst * cosine + imaginaryFirst * sine),
        imaginaryLast - (imaginaryFirst * cosine - realFirst * sine)
      ) /
      (2 * Math.abs(sine));
    const reflected =
      Math.hypot(
        realLast - (realFirst * cosine - imaginaryFirst * sine),
        imaginaryLast - (imaginaryFirst * cosine + realFirst * sine)
      ) /
      (2 * Math.abs(sine));
    return {
      forward,
      reflection: reflected / forward,
      flux: groupSpeed * forward ** 2
    };
  };
  return {offshore: pair(0, offshore), onshore: pair(2, onshore)};
}

const SOLITARY_DEPTH = 1;
const SOLITARY_AMPLITUDE = 0.08;
const SOLITARY_SPEED = Math.sqrt(GRAVITY * (SOLITARY_DEPTH + SOLITARY_AMPLITUDE));

export function makeSolitaryCase({
  width = 390,
  cellSize = 0.2,
  origin = 22,
  timeStep = 0.009,
  steps = 820
} = {}) {
  const depth = SOLITARY_DEPTH;
  const amplitude = SOLITARY_AMPLITUDE;
  const speed = SOLITARY_SPEED;
  const length = width * cellSize;
  const inverseWidth = Math.sqrt((0.75 * amplitude) / depth ** 3);
  const surface = (position: number) =>
    amplitude / Math.cosh(inverseWidth * (position - origin)) ** 2;
  const initialState = new Float32Array(8 * width);
  for (let cell = 0; cell < 2 * width; cell++) {
    const column = cell % width;
    initialState[4 * cell] = surface((column + 0.5) * cellSize);
    const face = surface((column + 1) * cellSize + (speed * timeStep) / 2);
    initialState[4 * cell + 1] = (speed * face) / (depth + face);
  }
  return {
    grid: makeGPURasterMetadata({width, height: 2, cellSize}),
    elevation: new Float32Array(2 * width).fill(-depth),
    initialState,
    maximumDepth: 1.2,
    timeStep,
    steps,
    amplitude,
    speed,
    origin,
    volume:
      (amplitude *
        (Math.tanh((length - origin) * inverseWidth) + Math.tanh(origin * inverseWidth))) /
      inverseWidth,
    squaredIntegral: (4 * amplitude ** 2) / (3 * inverseWidth)
  };
}

/** A short closed channel with 4 m of crest travel and negligible wall tails. */
export function makeCompactSolitaryCase() {
  const steps = 48;
  // Eight cells of travel put the analytic crest on a cell centre at both reads.
  return makeSolitaryCase({
    width: 96,
    cellSize: 0.5,
    origin: 19.25,
    timeStep: 4 / (steps * SOLITARY_SPEED),
    steps
  });
}

export function measureSolitary(surface: ArrayLike<number>, width: number, cellSize: number) {
  let volume = 0;
  let squaredIntegral = 0;
  let crest = 0;
  for (let column = 0; column < width; column++) {
    const value = surface[column];
    volume += value;
    squaredIntegral += value ** 2;
    if (value > surface[crest]) crest = column;
  }
  const rowVolume = volume * cellSize;
  let rowDifference = 0;
  for (let cell = width; cell < surface.length; cell++) {
    volume += surface[cell];
    rowDifference = Math.max(rowDifference, Math.abs(surface[cell] - surface[cell % width]));
  }
  let offset = 0;
  if (crest > 0 && crest + 1 < width) {
    const left = surface[crest - 1];
    const right = surface[crest + 1];
    const curvature = left - 2 * surface[crest] + right;
    if (curvature < 0) offset = (left - right) / (2 * curvature);
  }
  return {
    volume: volume * cellSize ** 2,
    rowVolume,
    rowDifference,
    squaredIntegral: squaredIntegral * cellSize,
    crest,
    crestPosition: (crest + 0.5 + offset) * cellSize
  };
}
