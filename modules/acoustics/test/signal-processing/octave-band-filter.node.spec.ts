// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {filterOctaveBand, splitOctaveBands} from '@luma-contributors/acoustics/signal-processing';
import {expect, test} from 'vitest';

test('reconstructs seeded wideband noise across all six bands', () => {
  let state = 39;
  const signal = Float32Array.from({length: 16000}, () => {
    state = (Math.imul(state, 16807) >>> 0) % 2147483647;
    return (state / 2147483647) * 2 - 1;
  });
  const bands = splitOctaveBands(signal, 48000);
  expect(bands).toHaveLength(6);
  let signalEnergy = 0;
  let errorEnergy = 0;
  for (let sample = 4096; sample < signal.length - 4096; sample++) {
    const reconstructed = bands.reduce((sum, band) => sum + band[sample], 0);
    signalEnergy += signal[sample] ** 2;
    errorEnergy += (reconstructed - signal[sample]) ** 2;
  }
  // Relative RMS reconstruction tolerance in the interior.
  expect(Math.sqrt(errorEnergy / signalEnergy)).toBeLessThan(1e-6);
});

test.each([48000, 6000])('matches prewarped Butterworth sine gains at %i Hz', sampleRate => {
  const frequency = 1000;
  const signal = Float64Array.from({length: sampleRate * 2}, (_, sample) =>
    Math.sin((2 * Math.PI * frequency * sample) / sampleRate)
  );
  const centers = [125, 250, 500, 1000, 2000, 4000];
  const bands = splitOctaveBands(signal, sampleRate);
  let remainingGain = 1;
  const energies = bands.map((band, index) => {
    const crossover = Math.sqrt(centers[index] * centers[index + 1]);
    const warpedRatio =
      Math.tan((Math.PI * frequency) / sampleRate) / Math.tan((Math.PI * crossover) / sampleRate);
    const lowGain = index === 5 ? 1 : 1 / (1 + warpedRatio ** 4);
    const expectedGain = remainingGain * lowGain;
    remainingGain *= 1 - lowGain;
    let signalEnergy = 0;
    let actualEnergy = 0;
    let errorEnergy = 0;
    for (let sample = sampleRate / 2; sample < (3 * sampleRate) / 2; sample++) {
      signalEnergy += signal[sample] ** 2;
      actualEnergy += band[sample] ** 2;
      errorEnergy += (band[sample] - signal[sample] * expectedGain) ** 2;
    }
    // Relative RMS waveform tolerance verifies phase as well as magnitude.
    expect(Math.sqrt(errorEnergy / signalEnergy)).toBeLessThan(1e-6);
    return actualEnergy;
  });
  expect(filterOctaveBand(signal, sampleRate, 3)).toEqual(bands[3]);
  // The exact filters give 92.45% at 6 kHz and 86.40% at 48 kHz.
  if (sampleRate === 6000) {
    expect(energies[3] / energies.reduce((sum, energy) => sum + energy, 0)).toBeGreaterThan(0.9);
  }
});

test('routes the remainder to the last available band below Nyquist', () => {
  const signal = Float64Array.of(0, 1, 0, -1, 0);
  const bands = splitOctaveBands(signal, 4000);
  expect(bands[5]).toEqual(new Float64Array(signal.length));
  for (const [sample, pressure] of signal.entries()) {
    // Absolute reconstruction tolerance, including near signal boundaries.
    expect(Math.abs(bands.reduce((sum, band) => sum + band[sample], 0) - pressure)).toBeLessThan(
      1e-12
    );
  }
});

test('attenuates both adjacent octave centres by the sixth-order Butterworth response', () => {
  const sampleRate = 16000;
  const center = 500;
  const warp = (frequency: number) => Math.tan((Math.PI * frequency) / sampleRate);
  const lower = warp(center / Math.SQRT2);
  const upper = warp(center * Math.SQRT2);
  const results = [250, 500, 1000].map(frequency => {
    const signal = Float64Array.from({length: sampleRate * 2}, (_, sample) =>
      Math.sin((2 * Math.PI * frequency * sample) / sampleRate)
    );
    // Evaluate the steady-state response of the two-sided filter to a single tone.
    const output = filterOctaveBand(signal, sampleRate, 2, {mode: 'analysis'});
    let outputEnergy = 0;
    for (let sample = sampleRate / 2; sample < (3 * sampleRate) / 2; sample++) {
      outputEnergy += output[sample] ** 2;
    }
    // Independent pole product of the analog sixth-order prototype after frequency
    // transformation. Production computes the closed-form magnitude directly.
    const omega = warp(frequency);
    const bandwidth = (upper - lower) * omega;
    let power = 1;
    const order = 6;
    for (let pole = 0; pole < order; pole++) {
      const angle = Math.PI / 2 + ((2 * pole + 1) * Math.PI) / (2 * order);
      const real = lower * upper - omega ** 2 + bandwidth * Math.sin(angle);
      const imaginary = -bandwidth * Math.cos(angle);
      power *= bandwidth ** 2 / (real ** 2 + imaginary ** 2);
    }
    const expected = 10 * Math.log10(power);
    return {frequency, actual: 10 * Math.log10((2 * outputEnergy) / sampleRate), expected};
  });
  console.info('Octave analysis sine levels (dB)', results);
  for (const {actual, expected, frequency} of results) {
    // Allow transform roundoff and exclude the legacy -14 dB neighbour level.
    expect(Math.abs(actual - expected)).toBeLessThan(1e-11);
    if (frequency !== center) expect(actual).toBeLessThan(-30);
  }
});
