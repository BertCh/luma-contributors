// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import {
  AIR_ABSORPTION_DECIBELS_PER_KILOMETRE,
  computeAirAbsorption,
  computeHybridImpulseResponse,
  computeImpulseResponse,
  computeRoomAcousticMetrics,
  getMixingTime,
  getShoeboxFaceAdmittances,
  type ImpulseResponseOptions,
  renderSharedLateTail,
  ROOM_PRESETS
} from '@luma-contributors/acoustics/room-acoustics';
import {
  computeInverseRealFourierTransform,
  computeRealFourierTransform,
  createRealFourierTransformPlan,
  getNextPowerOfTwo
} from '../../src/signal-processing/fourier-transform';
import {createHallWaveGrid3D} from '../../src/wave-simulation/wave-equation-3d-grid';

const SPEED_OF_SOUND = 343;

function createRoomOptions(
  width: number,
  depth: number,
  height: number,
  absorption: number
): ImpulseResponseOptions {
  const material = {
    name: 'Uniform',
    absorption: [absorption, absorption, absorption, absorption, absorption, absorption] as const
  };
  return {
    room: {
      kind: 'shoebox',
      width,
      depth,
      height,
      surfaces: {
        left: material,
        right: material,
        front: material,
        back: material,
        floor: material,
        ceiling: material
      }
    },
    sourcePosition: [0.175 * width, 0.3 * depth, 0.38 * height],
    listenerPosition: [0.692 * width, 0.622 * depth, 0.44 * height],
    sampleRate: 16000
  };
}

function measureSpectrum(
  signal: Float32Array | Float64Array,
  sampleRate: number,
  start: number,
  end: number,
  decayRate = 0
) {
  const samples = signal.subarray(Math.round(start * sampleRate), Math.round(end * sampleRate));
  const windowed = Float64Array.from(samples, (value, index) => {
    const window = Math.sin((Math.PI * index) / (samples.length - 1)) ** 2;
    return value * window * Math.exp((decayRate * (start + index / sampleRate)) / 2);
  });
  const plan = createRealFourierTransformPlan(getNextPowerOfTwo(2 * samples.length));
  const real = new Float64Array(plan.binCount);
  const imaginary = new Float64Array(plan.binCount);
  computeRealFourierTransform(plan, windowed, real, imaginary);
  const normalization = (plan.size * samples.length * 3) / 8;
  return {
    binWidth: sampleRate / plan.size,
    power: real.map(
      (value, index) =>
        ((index === 0 || index === plan.size / 2 ? 1 : 2) * (value ** 2 + imaginary[index] ** 2)) /
        normalization
    )
  };
}

function measureBandPower(
  spectrum: ReturnType<typeof measureSpectrum>,
  lower: number,
  upper: number
): number {
  let power = 0;
  for (
    let bin = Math.ceil(lower / spectrum.binWidth);
    bin < Math.min(spectrum.power.length, upper / spectrum.binWidth);
    bin++
  ) {
    power += spectrum.power[bin];
  }
  return power;
}

test('rejects a pressure pedestal in the studio and crosses both handover boundaries continuously', () => {
  const options = {
    ...ROOM_PRESETS.studio,
    sampleRate: 16000,
    maximumCellCount: 60000,
    duration: 0.9,
    fdtdDuration: 0.6
  };
  const [response] = computeHybridImpulseResponse(options).channels;
  const late = response.subarray(0.2 * options.sampleRate, 0.6 * options.sampleRate);
  const mean = late.reduce((sum, pressure) => sum + pressure, 0) / late.length;
  const rootMeanSquare = Math.sqrt(
    late.reduce((sum, pressure) => sum + pressure ** 2, 0) / late.length
  );
  const differences = [0.6, 0.65].map(time => {
    const index = Math.round(time * options.sampleRate);
    return Math.abs(response[index] - response[index - 1]);
  });
  console.info('Studio pressure', {
    mean,
    rootMeanSquare,
    fraction: Math.abs(mean) / rootMeanSquare,
    differences
  });
  // A finite 0.4 s window leaves a phase-dependent mean (~2e-4 of RMS).
  // A 0.001 limit allows that residual and excludes the old near-unity pedestal.
  expect(Math.abs(mean) / rootMeanSquare).toBeLessThan(0.001);
  // For band-limited pressure a handoff edge should be small relative to the outgoing field.
  expect(Math.max(...differences)).toBeLessThan(rootMeanSquare / 4);
});

test('matches the 63 and 125 Hz specular image-source levels without crossover gain matching', () => {
  const options = createRoomOptions(5.1, 4.3, 3.7, 0.01);
  const maximumCellCount = 51 * 43 * 37;
  const {grid, modelledDimensions} = createHallWaveGrid3D(options.room, {maximumCellCount});
  const [width, depth, height] = modelledDimensions;
  const sourcePosition = [
    grid.origin[0] + 9 * grid.cellSize,
    grid.origin[1] + 13 * grid.cellSize,
    grid.origin[2] + 13 * grid.cellSize
  ] as const;
  const duration = 0.46;
  // Each axis contributes at most distance × |direction| / extent + 1 hits.
  // Cauchy–Schwarz bounds their sum for every arrival in the entire record.
  const maximumReflectionOrder =
    Math.ceil(SPEED_OF_SOUND * duration * Math.hypot(1 / width, 1 / depth, 1 / height)) + 3;
  const settings = {
    ...options,
    sourcePosition,
    room: {...options.room, width, depth, height},
    maximumCellCount,
    duration,
    fdtdDuration: 0.4,
    crossoverFrequency: 200,
    maximumReflectionOrder,
    lateReverberation: false,
    levelMatching: false
  };
  const expected = measureSpectrum(
    computeImpulseResponse(settings).channels[0],
    settings.sampleRate,
    0,
    0.4
  );
  const actual = measureSpectrum(
    computeHybridImpulseResponse(settings).channels[0],
    settings.sampleRate,
    0,
    0.4
  );
  const errors = [63, 125].map(
    center =>
      10 *
      Math.log10(
        measureBandPower(actual, center / Math.SQRT2, center * Math.SQRT2) /
          measureBandPower(expected, center / Math.SQRT2, center * Math.SQRT2)
      )
  );
  console.info('Unmatched specular octave errors (dB)', errors);
  // A 1 dB budget covers grid dispersion and the finite window, but rejects the
  // expected level change if the inverse source normalization is omitted.
  for (const error of errors) expect(Math.abs(error)).toBeLessThan(1);
});

test.each([
  [12, 9, 5],
  [30, 24, 12]
])('preserves diffuse level and the %i×%i×%i m seam across seeds', (width, depth, height) => {
  const absorption = 0.2;
  const options = {
    ...createRoomOptions(width, depth, height, absorption),
    duration: 1.4,
    crossfadeTime: 0.02
  };
  const volume = width * depth * height;
  const area = 2 * (width * depth + width * height + depth * height);
  // A spherical shell sweeps out 4πr² c / sampleRate per sample. One image per
  // room volume, each contributing 1/r² energy, leaves 4πc / (V × sampleRate).
  const power = (4 * Math.PI * SPEED_OF_SOUND) / (volume * options.sampleRate);
  const decayRate = (-SPEED_OF_SOUND * area * Math.log1p(-absorption)) / (4 * volume);
  const mixing = getMixingTime(options.room);
  const first = mixing + 0.07;
  const last = first + 0.95;
  const boundaries = [
    125 * Math.SQRT1_2,
    ...[125, 250, 500, 1000, 2000, 4000].map(center => center * Math.SQRT2)
  ];
  const shared = new Float64Array(6);
  const combined = new Float64Array(6);
  const sharedLowLevels: number[] = [];
  const combinedLowLevels: number[] = [];
  let before = 0;
  let after = 0;
  for (let seed = 1; seed <= 12; seed++) {
    const [tail] = renderSharedLateTail({...options, seed});
    const rendered = computeImpulseResponse({...options, seed});
    const [response] = rendered.channels;
    const tailSpectrum = measureSpectrum(tail, options.sampleRate, first, last, decayRate);
    const responseSpectrum = measureSpectrum(response, options.sampleRate, first, last, decayRate);
    for (let band = 0; band < 6; band++) {
      shared[band] += measureBandPower(tailSpectrum, boundaries[band], boundaries[band + 1]) / 12;
      combined[band] +=
        measureBandPower(responseSpectrum, boundaries[band], boundaries[band + 1]) / 12;
    }
    sharedLowLevels.push(
      10 * Math.log10(measureBandPower(tailSpectrum, boundaries[0], boundaries[1]))
    );
    combinedLowLevels.push(
      10 * Math.log10(measureBandPower(responseSpectrum, boundaries[0], boundaries[1]))
    );
    const handover = rendered.mixingTime;
    // The calibration window should be made of reflected arrivals, with a margin
    // for the two-tap fractional delay of the direct pulse.
    expect(handover - 0.02).toBeGreaterThan(rendered.directDelay);
    const compensatedEnergy = (start: number, end: number) => {
      let energy = 0;
      const firstSample = Math.ceil(start * options.sampleRate);
      const lastSample = Math.ceil(end * options.sampleRate);
      for (let sample = firstSample; sample < lastSample; sample++) {
        energy += response[sample] ** 2 * Math.exp((decayRate * sample) / options.sampleRate);
      }
      return energy / (lastSample - firstSample);
    };
    before += compensatedEnergy(handover - 0.02, handover);
    after += compensatedEnergy(handover + 0.02, handover + 0.04);
  }
  const getErrors = (measured: Float64Array) =>
    measured.map(
      (value, band) =>
        10 *
        Math.log10(
          value / ((power * (boundaries[band + 1] - boundaries[band]) * 2) / options.sampleRate)
        )
    );
  const sharedErrors = getErrors(shared);
  const combinedErrors = getErrors(combined);
  const measureDeviation = (levels: readonly number[]) => {
    const mean = levels.reduce((sum, value) => sum + value, 0) / levels.length;
    return Math.sqrt(
      levels.reduce((sum, value) => sum + (value - mean) ** 2, 0) / (levels.length - 1)
    );
  };
  const seedDeviations = [sharedLowLevels, combinedLowLevels].map(measureDeviation);
  const seam = 10 * Math.log10(after / before);
  console.info('Diffuse levels (dB)', {
    sharedErrors: [...sharedErrors],
    combinedErrors: [...combinedErrors],
    seedDeviations,
    seam
  });
  // Broadband power must partition by bandwidth. The 0.5 dB budget allows
  // finite-realization noise and excludes the amplitude-complementary bank's loss.
  for (const error of [...sharedErrors, ...combinedErrors])
    expect(Math.abs(error)).toBeLessThan(0.5);
  for (const deviation of seedDeviations) expect(deviation).toBeLessThan(0.7);
  expect(Math.abs(seam)).toBeLessThan(1);
});

test('interprets material absorption as a Paris wall-flux average', () => {
  const errors = [0.001, 0.02, 0.1, 0.3, 0.5, 0.9, 0.951, 1].map(absorption => {
    const [admittance] = getShoeboxFaceAdmittances(
      createRoomOptions(5.1, 4.3, 3.7, absorption).room
    );
    // Midpoint quadrature in angle, independent of the integrated closed form.
    let integrated = 0;
    const step = Math.PI / 400000;
    for (let index = 0; index < 200000; index++) {
      const angle = (index + 0.5) * step;
      const cosine = Math.cos(angle);
      const reflection = (cosine - admittance) / (cosine + admittance);
      integrated += (1 - reflection ** 2) * Math.sin(2 * angle) * step;
    }
    return integrated - Math.min(absorption, 0.951222013844);
  });
  console.info('Paris round-trip errors', errors);
  // Quadrature error is roughly 1e-11, and normal-incidence inversion misses by up to 0.17.
  for (const error of errors) expect(Math.abs(error)).toBeLessThan(1e-9);
});

test.each([
  [50, [0.445, 1.32, 2.73, 4.66, 9.86, 29.4]],
  [70, [0.339, 1.13, 2.8, 4.98, 9.02, 22.9]]
] as const)('agrees with the ISO 9613-1 table at %i percent humidity', (relativeHumidity, expected) => {
  // ISO 9613-1:1993 Table 1, 20 °C and 101.325 kPa, reproduced in
  // https://ilm-perso.univ-lyon1.fr/~pvincent/docaudio/atmospheric-attenuation.pdf.
  // The tabulated 4 kHz band uses 3981.07 Hz. The table's precision excludes 32.8.
  const atmosphere = {temperature: 20, relativeHumidity, pressure: 101.325};
  const actual = expected.map((_, band) =>
    computeAirAbsorption(1000 * 10 ** (0.3 * (band - 3)), atmosphere)
  );
  // The package's nominal 4000 Hz center is distinct from the table's exact 3981.07 Hz.
  console.info('Atmospheric absorption (dB/km)', {
    tableCenters: actual,
    packageCenters: AIR_ABSORPTION_DECIBELS_PER_KILOMETRE
  });
  expect(Math.abs(AIR_ABSORPTION_DECIBELS_PER_KILOMETRE[5] - 29.67)).toBeLessThan(0.01);
  for (let band = 0; band < expected.length; band++) {
    expect(Math.abs(actual[band] - expected[band])).toBeLessThan(0.1);
  }
});

test('recovers independently generated octave decays with unequal T60s', () => {
  const sampleRate = 16000;
  const plan = createRealFourierTransformPlan(1024);
  const response = new Float64Array(8 * sampleRate);
  const real = new Float64Array(plan.binCount);
  const imaginary = new Float64Array(plan.binCount);
  const buffer = new Float64Array(plan.size);
  const targets = [4, 2, 1, 0.75, 0.65, 0.5];
  let state = 929;
  for (const [band, target] of targets.entries()) {
    real.fill(0);
    imaginary.fill(0);
    const center = 125 * 2 ** band;
    const first = Math.ceil(((center / 1.16) * plan.size) / sampleRate);
    const last = Math.floor((center * 1.16 * plan.size) / sampleRate);
    // Independent Fourier-domain rectangular mask with equal-power sinusoids and random phases.
    for (let bin = first; bin <= last; bin++) {
      state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
      const phase = (2 * Math.PI * state) / 2 ** 32;
      real[bin] = Math.cos(phase);
      imaginary[bin] = Math.sin(phase);
    }
    computeInverseRealFourierTransform(plan, real, imaginary, buffer);
    const amplitude = plan.size / Math.sqrt(2 * (last - first + 1));
    for (let index = 0; index < response.length; index++) {
      response[index] +=
        amplitude * buffer[index % plan.size] * 10 ** ((-3 * index) / (target * sampleRate));
    }
  }
  const measured = computeRoomAcousticMetrics(response, sampleRate).bands.map(
    band => band.reverberationTime
  );
  console.info('Measured octave T30 (s)', measured);
  // A periodic realization minimizes sampling scatter while retaining distinct
  // stationary octave spectra. 3% rejects leakage from the long adjacent bands.
  measured.forEach((value, band) => expect(Math.abs(value / targets[band] - 1)).toBeLessThan(0.03));
});
