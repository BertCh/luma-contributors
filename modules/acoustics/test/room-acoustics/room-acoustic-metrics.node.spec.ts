// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {computeRoomAcousticMetrics} from '@luma-contributors/acoustics/room-acoustics';
import {expect, test} from 'vitest';

test('measures exponential noise decay and early energy from a delayed direct arrival', () => {
  const sampleRate = 48000;
  const decayTime = 2;
  const onset = Math.round(0.173 * sampleRate);
  const response = new Float64Array(onset + 4 * sampleRate);
  let randomState = 57091;
  for (let sample = onset; sample < response.length; sample++) {
    randomState = (Math.imul(1664525, randomState) + 1013904223) >>> 0;
    const pressure = (randomState / 2 ** 32) * 2 - 1;
    response[sample] =
      pressure * Math.exp((-3 * Math.LN10 * (sample - onset)) / (sampleRate * decayTime));
  }
  const {bands, broadband} = computeRoomAcousticMetrics(response, sampleRate);
  expect(bands.map(band => band.centerFrequency)).toEqual([125, 250, 500, 1000, 2000, 4000]);
  const energyRate = (6 * Math.LN10) / decayTime;
  const late80 = Math.exp(-energyRate * 0.08);
  const expectedClarity = 10 * Math.log10((1 - late80) / late80);
  const expectedDefinition = 1 - Math.exp(-energyRate * 0.05);
  for (const metrics of [broadband, bands[2], bands[4], bands[5]]) {
    // Tolerate 5% slopes, 0.3 dB C80, and 0.03 D50 for the finite noise realization.
    expect(Math.abs(metrics.reverberationTime / decayTime - 1)).toBeLessThan(0.05);
    expect(Math.abs(metrics.earlyDecayTime / decayTime - 1)).toBeLessThan(0.05);
    expect(Math.abs(metrics.clarity80 - expectedClarity)).toBeLessThan(0.3);
    expect(Math.abs(metrics.definition50 - expectedDefinition)).toBeLessThan(0.03);
  }
});

test('uses the first -20 dB arrival, with half-open clarity and definition windows', () => {
  const response = new Float32Array(500);
  response[30] = 0.05; // Below the onset threshold.
  response[100] = -0.125; // The direct arrival precedes the absolute peak.
  response[149] = 1;
  response[150] = 0.5;
  response[180] = 0.5;
  const {broadband} = computeRoomAcousticMetrics(response, 1000);
  // At 1 kHz the 150th and 180th samples begin the late windows. Absolute tolerance 1e-12.
  expect(
    Math.abs(broadband.clarity80 - 10 * Math.log10((1 / 64 + 1 + 1 / 4) / (1 / 4)))
  ).toBeLessThan(1e-12);
  expect(Math.abs(broadband.definition50 - (1 / 64 + 1) / (1 / 64 + 1 + 1 / 2))).toBeLessThan(
    1e-12
  );
});

test('reports unavailable decay fits for silence or a response that ends above -35 dB', () => {
  const silent = computeRoomAcousticMetrics(new Float32Array(64), 1000);
  for (const metrics of [silent.broadband, ...silent.bands]) {
    expect(metrics.reverberationTime).toBeNaN();
    expect(metrics.earlyDecayTime).toBeNaN();
    expect(metrics.clarity80).toBeNaN();
    expect(metrics.definition50).toBeNaN();
  }
  const truncated = new Float64Array(64);
  truncated.fill(1, 0, 32);
  const {broadband} = computeRoomAcousticMetrics(truncated, 1000);
  expect(broadband.reverberationTime).toBeNaN();
  expect(broadband.earlyDecayTime).toBeGreaterThan(0);
  expect(broadband.clarity80).toBe(Infinity);
  expect(broadband.definition50).toBe(1);
});
