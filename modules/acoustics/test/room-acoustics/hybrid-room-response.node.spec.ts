// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {beforeAll, expect, test} from 'vitest';
import type {Vector3Tuple} from '../../src/modal-analysis/modal-model';
import {
  deconvolveRoomPressure,
  filterRoomCrossoverBand
} from '../../src/room-acoustics/hybrid-crossover';
import {
  computeHybridImpulseResponse,
  createRoomSourcePulse,
  getRoomSourceTerm,
  getShoeboxFaceAdmittances,
  type HybridRoomImpulseResponse,
  type HybridImpulseResponseOptions,
  simulateRoomPressureResponse3D
} from '../../src/room-acoustics/hybrid-room-response';
import {
  computeImpulseResponse,
  type RoomImpulseResponse
} from '../../src/room-acoustics/image-source-method';
import {ROOM_PRESETS} from '../../src/room-acoustics/room-presets';
import type {SurfaceMaterial} from '../../src/room-acoustics/room-types';
import {
  createBiquadState,
  designBiquadFilter,
  processBiquadBlock
} from '../../src/signal-processing/filters';
import {
  computeRealFourierTransform,
  createRealFourierTransformPlan
} from '../../src/signal-processing/fourier-transform';
import {
  createHallWaveGrid3D,
  estimateWaveSimulationCost3D
} from '../../src/wave-simulation/wave-equation-3d-grid';

const SAMPLE_RATE = 16_000;
const CROSSOVER_FREQUENCY = 150;
const SPEED_OF_SOUND = 343;
const STUDIO_OPTIONS = {
  ...ROOM_PRESETS.studio,
  sampleRate: SAMPLE_RATE,
  duration: 0.45,
  maximumCellCount: 60_000,
  crossoverFrequency: CROSSOVER_FREQUENCY
} satisfies HybridImpulseResponseOptions;

let studioHybrid: HybridRoomImpulseResponse;
let studioImageSource: RoomImpulseResponse;

beforeAll(() => {
  studioHybrid = computeHybridImpulseResponse(STUDIO_OPTIONS);
  studioImageSource = computeImpulseResponse(STUDIO_OPTIONS);
});

function filterReference(signal: Float32Array, type: 'lowpass' | 'highpass'): Float64Array {
  const coefficients = designBiquadFilter({
    type,
    frequency: CROSSOVER_FREQUENCY,
    sampleRate: SAMPLE_RATE,
    qualityFactor: Math.SQRT1_2
  });
  const output = new Float64Array(signal.length);
  processBiquadBlock(coefficients, createBiquadState(), signal, output);
  processBiquadBlock(coefficients, createBiquadState(), output, output);
  return output;
}

function getPeak(signal: Float64Array, startSample: number, endSample: number) {
  let sample = startSample;
  for (let sampleIndex = startSample + 1; sampleIndex < endSample; sampleIndex++) {
    if (Math.abs(signal[sampleIndex]) > Math.abs(signal[sample])) {
      sample = sampleIndex;
    }
  }
  return {amplitude: signal[sample], time: sample / SAMPLE_RATE};
}

function getOnset(signal: Float32Array): number {
  let peak = 0;
  for (const pressure of signal) {
    peak = Math.max(peak, Math.abs(pressure));
  }
  return signal.findIndex(pressure => Math.abs(pressure) > peak * 0.1) / SAMPLE_RATE;
}

function getPowerSpectrum(signal: Float32Array | Float64Array) {
  const plan = createRealFourierTransformPlan(65_536);
  const real = new Float64Array(plan.binCount);
  const imaginary = new Float64Array(plan.binCount);
  computeRealFourierTransform(plan, signal, real, imaginary);
  return {
    power: real.map((value, bin) => value ** 2 + imaginary[bin] ** 2),
    binWidth: SAMPLE_RATE / plan.size
  };
}

function reportTiming(label: string, response: HybridRoomImpulseResponse): void {
  console.info(label, response.diagnostics.computeMilliseconds);
}

test('supports normal-incidence faces and both Gaussian source pulse modes', () => {
  const room = ROOM_PRESETS.studio.room;
  const faces = ['left', 'right', 'front', 'back', 'floor', 'ceiling'] as const;
  // Independent plane-wave relation: alpha = 1 - R², R = (1 - beta) / (1 + beta).
  const admittances = getShoeboxFaceAdmittances(room, 2, 'normal-incidence');
  for (const [faceIndex, face] of faces.entries()) {
    const reflection = (1 - admittances[faceIndex]) / (1 + admittances[faceIndex]);
    expect(1 - reflection ** 2).toBeCloseTo(room.surfaces[face].absorption[2], 12);
  }
  expect(getShoeboxFaceAdmittances(room)).toEqual(getShoeboxFaceAdmittances(room, 0));

  const frequency = 375;
  const pulse = createRoomSourcePulse(frequency, 'gaussian');
  expect(pulse.delay).toBeCloseTo(5 * pulse.standardDeviation, 14);
  expect(Math.exp(-2 * (Math.PI * frequency * pulse.standardDeviation) ** 2)).toBeCloseTo(
    0.001,
    14
  );
  const timeStep = pulse.standardDeviation / 40;
  const cellSize = 0.1;
  let area = 0;
  for (let stepIndex = 0; stepIndex <= 400; stepIndex++) {
    const source = getRoomSourceTerm(
      timeStep,
      cellSize,
      SPEED_OF_SOUND,
      SAMPLE_RATE,
      pulse,
      stepIndex
    );
    area += (source * cellSize ** 3 * SAMPLE_RATE) / (4 * Math.PI * SPEED_OF_SOUND ** 2 * timeStep);
  }
  // The simulated ±5σ interval omits about 5.73 × 10⁻⁷ of the Gaussian area.
  expect(Math.abs(area - (1 - 5.733e-7))).toBeLessThan(1e-7);
  const differentiated = createRoomSourcePulse(frequency);
  let net = 0;
  let absolute = 0;
  // Use non-integer steps per standard deviation to catch asymmetric endpoint truncation.
  for (let step = 0; step < 480; step++) {
    const value = getRoomSourceTerm(
      differentiated.standardDeviation / 39.7,
      cellSize,
      SPEED_OF_SOUND,
      SAMPLE_RATE,
      differentiated,
      step
    );
    net += value;
    absolute += Math.abs(value);
  }
  expect(Math.abs(net) / absolute).toBeLessThan(1e-14);
});

test('recovers the 1/r direct sound and arrival time before any wall return', () => {
  const absorbing: SurfaceMaterial = {name: 'Matched', absorption: [1, 1, 1, 1, 1, 1]};
  const room = {
    ...ROOM_PRESETS.studio.room,
    surfaces: {
      left: absorbing,
      right: absorbing,
      front: absorbing,
      back: absorbing,
      floor: absorbing,
      ceiling: absorbing
    }
  };
  const maximumCellCount = 90_000;
  const {grid, modelledDimensions} = createHallWaveGrid3D(room, {maximumCellCount});
  // Put the monopole exactly at its cell centre and place the receiver 2 m away.
  const sourcePosition: Vector3Tuple = [
    grid.origin[0] + 20 * grid.cellSize,
    grid.origin[1] + Math.floor(grid.cellCountY / 2) * grid.cellSize,
    grid.origin[2] + Math.floor(grid.cellCountZ / 2) * grid.cellSize
  ];
  const listenerPosition: Vector3Tuple = [
    sourcePosition[0] + 2,
    sourcePosition[1],
    sourcePosition[2]
  ];
  const options = {
    ...STUDIO_OPTIONS,
    room,
    sourcePosition,
    listenerPosition,
    maximumCellCount,
    duration: 0.1,
    maximumReflectionOrder: 0,
    wallAbsorption: 'normal-incidence' as const,
    lateReverberation: false,
    levelMatching: false
  };
  const hybrid = computeHybridImpulseResponse(options);
  const [direct] = computeImpulseResponse(options).channels;
  expect(direct.reduce((sum, pressure) => sum + pressure, 0)).toBeCloseTo(0.5, 7);
  // Analytic inverse Fourier transform of 1 / (1 + (f/fc)^4) gives the
  // pressure removed by the 24 Hz DC blocker. The reference direct-path area
  // above remains 1/r. The hybrid deconvolution crops the same pre-arrival samples.
  const delay = 2 / SPEED_OF_SOUND;
  const cutoff = 24;
  const directWithoutDC = Float32Array.from(direct, (value, index) => {
    const time = Math.abs(index / SAMPLE_RATE - delay);
    const angle = Math.SQRT2 * Math.PI * cutoff * time;
    const removed =
      (((Math.PI * cutoff) / Math.SQRT2) * Math.exp(-angle) * (Math.cos(angle) + Math.sin(angle))) /
      (2 * SAMPLE_RATE);
    return value - removed;
  });
  const referenceLow = filterReference(directWithoutDC, 'lowpass');
  const referenceHigh = filterReference(direct, 'highpass');
  const measuredLow = Float64Array.from(
    hybrid.channels[0],
    (pressure, sampleIndex) => pressure - referenceHigh[sampleIndex]
  );

  const [width, depth, height] = modelledDimensions;
  const [sourceWidth, sourceDepth, sourceHeight] = sourcePosition;
  const firstWallDistance = Math.min(
    2 * sourceWidth + 2,
    2 * (width - sourceWidth) - 2,
    Math.hypot(2, 2 * sourceDepth),
    Math.hypot(2, 2 * (depth - sourceDepth)),
    Math.hypot(2, 2 * sourceHeight),
    Math.hypot(2, 2 * (height - sourceHeight))
  );
  const firstSample = Math.floor((2 / SPEED_OF_SOUND - 0.001) * SAMPLE_RATE);
  const lastSample = Math.floor((firstWallDistance / SPEED_OF_SOUND) * SAMPLE_RATE);
  const referencePeak = getPeak(referenceLow, firstSample, lastSample);
  const measuredPeak = getPeak(measuredLow, firstSample, lastSample);
  const amplitudeError = Math.abs(measuredPeak.amplitude / referencePeak.amplitude - 1);
  const timeError = Math.abs(measuredPeak.time - referencePeak.time);
  reportTiming('Matched walls, direct only', hybrid);
  console.info('Direct peak error', {
    amplitudePercent: 100 * amplitudeError,
    milliseconds: 1000 * timeError
  });
  expect(referencePeak.time * SAMPLE_RATE).toBeLessThan(lastSample - 1);
  // Allow 5% for the grid and the finite-band inversion near the first wall
  // return. Skipping compensation for the DC blocker shifts the peak by ~20%.
  expect(amplitudeError).toBeLessThan(0.05);
  expect(timeError).toBeLessThanOrEqual(1 / SAMPLE_RATE + 0.0002);
});

// The default image-source render diverts scattered energy into a stochastic Eyring tail. The studio
// is not diffuse at 150 Hz (floor and ceiling absorb 1–2 %), so the specular FDTD field holds more
// low-band energy than that tail and matching attenuates it. Physical agreement is checked below
// with both models specular; here the gain is recorded and must stay inside the ±12 dB clamp.
test('reports the studio crossover octave mismatch against the diffuse-tail model', () => {
  const {levelMatchDecibels, crossoverBandDecibels} = studioHybrid.diagnostics;
  reportTiming('Studio mono', studioHybrid);
  console.info('Studio crossover octave', {levelMatchDecibels, ...crossoverBandDecibels});
  expect(levelMatchDecibels).toBeCloseTo(
    crossoverBandDecibels.imageSource - crossoverBandDecibels.fdtd,
    10
  );
  expect(levelMatchDecibels).toBeLessThan(0);
  expect(levelMatchDecibels).toBeGreaterThan(-12);
});

test('agrees within 3 dB when both studio models render specular propagation', () => {
  const {room} = STUDIO_OPTIONS;
  const {left, right, front, back, floor, ceiling} = room.surfaces;
  // The impedance boundary has no diffuse-scattering term. Keep the preset's dimensions,
  // positions and absorption, and remove scattering from its image-source reference.
  const specularRoom = {
    ...room,
    surfaces: {
      left: {...left, scattering: 0},
      right: {...right, scattering: 0},
      front: {...front, scattering: 0},
      back: {...back, scattering: 0},
      floor: {...floor, scattering: 0},
      ceiling: {...ceiling, scattering: 0}
    }
  };
  const response = computeHybridImpulseResponse({
    ...STUDIO_OPTIONS,
    room: specularRoom,
    lateReverberation: false,
    // Allow specular paths through the whole record. The default reflection order is chosen
    // to reach the much shorter image-source-to-diffuse handoff.
    maximumReflectionOrder: Math.ceil((STUDIO_OPTIONS.duration * SPEED_OF_SOUND) / room.height)
  });
  reportTiming('Studio specular reference', response);
  console.info('Studio specular crossover match (dB)', response.diagnostics.levelMatchDecibels);
  expect(Math.abs(response.diagnostics.levelMatchDecibels)).toBeLessThan(3);
});

test('preserves the audible onset and the image-source render metadata', () => {
  const distance = Math.hypot(1.5, 2);
  const delay = distance / SPEED_OF_SOUND;
  const onsetError = Math.abs(getOnset(studioHybrid.channels[0]) - delay);
  console.info('Studio onset error (ms)', 1000 * onsetError);
  expect(onsetError).toBeLessThan(0.0005);
  expect(studioHybrid.diagnostics.directDelay).toBeCloseTo(delay, 14);
  expect(studioHybrid.directDelay).toBe(studioImageSource.directDelay);
  expect(studioHybrid.mixingTime).toBe(studioImageSource.mixingTime);
  expect(studioHybrid.reverberationTime).toEqual(studioImageSource.reverberationTime);
  expect(studioHybrid.imageSourceCount).toBe(studioImageSource.imageSourceCount);
  expect(studioHybrid.sampleRate).toBe(studioImageSource.sampleRate);
  expect(studioHybrid.channels[0].length).toBe(studioImageSource.channels[0].length);
});

test('uses complementary LR4 filters with a flat complex sum and −6 dB at crossover', () => {
  const impulse = new Float64Array(SAMPLE_RATE);
  impulse[0] = 1;
  const low = filterRoomCrossoverBand(impulse, SAMPLE_RATE, CROSSOVER_FREQUENCY, 'lowpass');
  const high = filterRoomCrossoverBand(impulse, SAMPLE_RATE, CROSSOVER_FREQUENCY, 'highpass');
  const combined = low.map((value, sample) => value + high[sample]);
  const {power, binWidth} = getPowerSpectrum(combined);
  let maximumError = 0;
  for (let bin = Math.ceil(20 / binWidth); bin * binWidth <= 0.45 * SAMPLE_RATE; bin++) {
    maximumError = Math.max(maximumError, Math.abs(10 * Math.log10(power[bin])));
  }
  // Float64 roundoff is ~4.5e-13 dB. This also rejects a simple sum of
  // second-order Butterworth sections, which do not sum to a flat magnitude.
  expect(maximumError).toBeLessThan(5e-12);
  const crossoverLevels = [low, high].map(signal => {
    let real = 0;
    let imaginary = 0;
    for (let sampleIndex = 0; sampleIndex < signal.length; sampleIndex++) {
      const angle = (2 * Math.PI * CROSSOVER_FREQUENCY * sampleIndex) / SAMPLE_RATE;
      real += signal[sampleIndex] * Math.cos(angle);
      imaginary -= signal[sampleIndex] * Math.sin(angle);
    }
    return 20 * Math.log10(Math.hypot(real, imaginary));
  });
  console.info('LR4 response', {maximumError, crossoverLevels});
  for (const level of crossoverLevels) {
    expect(Math.abs(level - 20 * Math.log10(0.5))).toBeLessThan(2e-12);
  }
});

test('matches an internally run stereo response with precomputed pressure at the ordered ears', () => {
  const options = {
    ...STUDIO_OPTIONS,
    duration: 0.12,
    channelCount: 2,
    listenerAzimuth: Math.PI / 4,
    earSpacing: 0.24
  } satisfies HybridImpulseResponseOptions;
  const [width, depth, height] = options.listenerPosition;
  const widthOffset = (options.earSpacing / 2) * Math.cos(options.listenerAzimuth);
  const depthOffset = (options.earSpacing / 2) * Math.sin(options.listenerAzimuth);
  const receiverPositions: Vector3Tuple[] = [
    [width - widthOffset, depth - depthOffset, height],
    [width + widthOffset, depth + depthOffset, height]
  ];
  const {maximumValidFrequency} = createHallWaveGrid3D(options.room, {
    maximumCellCount: options.maximumCellCount
  });
  const pulse = createRoomSourcePulse(maximumValidFrequency);
  const pressureResponse = simulateRoomPressureResponse3D({
    ...options,
    receiverPositions,
    duration: options.duration + pulse.delay
  });
  expect(pressureResponse.signals).toHaveLength(2);
  expect(pressureResponse.signals[0][0]).toBe(0);
  expect(pressureResponse.signals[0]).toHaveLength(pressureResponse.stepCount + 1);

  const internal = computeHybridImpulseResponse(options);
  const injected = computeHybridImpulseResponse({...options, pressureResponse});
  reportTiming('Studio stereo', internal);
  expect(injected.channels).toEqual(internal.channels);
  expect(internal.channels).toHaveLength(2);
  expect(getOnset(internal.channels[1])).toBeGreaterThan(getOnset(internal.channels[0]));
  for (const [channelIndex, receiver] of receiverPositions.entries()) {
    const [sourceWidth, sourceDepth, sourceHeight] = options.sourcePosition;
    const distance = Math.hypot(
      receiver[0] - sourceWidth,
      receiver[1] - sourceDepth,
      receiver[2] - sourceHeight
    );
    expect(
      Math.abs(getOnset(internal.channels[channelIndex]) - distance / SPEED_OF_SOUND)
    ).toBeLessThan(0.0005);
  }
});

test('plumbing regression combines both low bands across the configured 50 ms overlap', () => {
  const options = {...STUDIO_OPTIONS, fdtdDuration: 0.08, levelMatching: false};
  const overlapDuration = 0.05;
  const handoffTime = options.fdtdDuration + overlapDuration;
  const {maximumValidFrequency} = createHallWaveGrid3D(options.room, options);
  const pulse = createRoomSourcePulse(maximumValidFrequency);
  const pressureResponse = simulateRoomPressureResponse3D({
    ...options,
    receiverPositions: [options.listenerPosition],
    duration: handoffTime + pulse.delay
  });

  const hybrid = computeHybridImpulseResponse({...options, pressureResponse});
  const referenceLow = filterReference(studioImageSource.channels[0], 'lowpass');
  const referenceHigh = filterReference(studioImageSource.channels[0], 'highpass');
  const handoffSample = Math.round(handoffTime * SAMPLE_RATE);
  const pressureLow = filterRoomCrossoverBand(
    deconvolveRoomPressure(
      pressureResponse.signals[0],
      pressureResponse.timeStep,
      SAMPLE_RATE,
      pulse,
      maximumValidFrequency,
      handoffSample
    ),
    SAMPLE_RATE,
    CROSSOVER_FREQUENCY,
    'lowpass'
  );
  const startSample = Math.round(options.fdtdDuration * SAMPLE_RATE);
  const overlapSamples = Math.round(overlapDuration * SAMPLE_RATE);
  const reference = Float32Array.from(referenceHigh, (high, sample) => {
    if (sample >= handoffSample) {
      return high + referenceLow[sample];
    }
    // A raised cosine has the same weight as sin²(π/2 × fractional fade time).
    const fraction = Math.max(0, (sample - startSample) / overlapSamples);
    const imageWeight = Math.sin((Math.PI / 2) * fraction) ** 2;
    return high + (1 - imageWeight) * pressureLow[sample] + imageWeight * referenceLow[sample];
  });
  let maximumError = 0;
  for (let sample = 0; sample < reference.length; sample++) {
    maximumError = Math.max(maximumError, Math.abs(reference[sample] - hybrid.channels[0][sample]));
  }
  expect(hybrid.diagnostics.fdtdDuration).toBe(options.fdtdDuration);
  expect(hybrid.diagnostics.levelMatchDecibels).toBe(0);
  expect(maximumError).toBeLessThan(1e-7);
  reportTiming('Studio short FDTD', hybrid);
});

test('estimates the default hall grid work without advancing the solver', () => {
  const preset = ROOM_PRESETS.concertHall;
  const hall = createHallWaveGrid3D(preset.room);
  const pulse = createRoomSourcePulse(hall.maximumValidFrequency);
  const estimate = estimateWaveSimulationCost3D(hall.grid, 1.5 + 0.05 + pulse.delay);
  const crossoverFrequency = Math.min(200, 0.6 * hall.maximumValidFrequency);
  expect(estimate.cellCount).toBeLessThanOrEqual(1_000_000);
  expect(estimate.stepCount).toBeGreaterThan(0);
  expect(estimate.maximumValidFrequency).toBe(hall.maximumValidFrequency);
  console.info('Concert hall (estimate only)', {
    ...estimate,
    cellSize: hall.grid.cellSize,
    timeStep: hall.grid.timeStep,
    modelledDimensions: hall.modelledDimensions,
    crossoverFrequency,
    directDelay: Math.hypot(3, 13, 0.75) / SPEED_OF_SOUND
  });
});
