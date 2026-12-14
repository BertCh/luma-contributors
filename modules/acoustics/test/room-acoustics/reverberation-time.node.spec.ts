// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  ROOM_PRESETS,
  type RoomGeometry,
  computeSchroederDecay,
  estimateReverberationTime,
  getAirAttenuationCoefficients,
  getMeanAbsorption,
  getMixingTime,
  getRoomSurfaceArea,
  getRoomVolume,
  measureReverberationTime
} from '@luma-contributors/acoustics/room-acoustics';
import {expect, test} from 'vitest';

const MATERIAL = {name: 'Test absorber', absorption: [0.2, 0.2, 0.2, 0.2, 0.2, 0.2]} as const;
const ROOM: RoomGeometry = {
  kind: 'shoebox',
  width: 10,
  depth: 8,
  height: 4,
  surfaces: {
    left: MATERIAL,
    right: MATERIAL,
    front: MATERIAL,
    back: MATERIAL,
    floor: MATERIAL,
    ceiling: MATERIAL
  }
};

test('computes shoebox geometry and area-weighted absorption', () => {
  const room: RoomGeometry = {
    ...ROOM,
    surfaces: {...ROOM.surfaces, floor: {name: 'Perfect absorber', absorption: [1, 1, 1, 1, 1, 1]}}
  };
  expect(getRoomVolume(room)).toBe(320);
  expect(getRoomSurfaceArea(room)).toBe(304);
  // The floor replaces 80 square metres of the original material. Absolute tolerance 1e-12.
  for (const absorption of getMeanAbsorption(room)) {
    expect(Math.abs(absorption - (224 * 0.2 + 80) / 304)).toBeLessThan(1e-12);
  }
  expect(Math.abs(getMixingTime(room) - Math.sqrt(320) / 1000)).toBeLessThan(1e-12);
});

test('matches the analytic Sabine and Eyring times for uniform absorption', () => {
  const diffuseConstant = (24 * Math.log(10)) / 343;
  const expectedSabine = (diffuseConstant * 320) / (0.2 * 304);
  const expectedEyring = (diffuseConstant * 320) / (-304 * Math.log(0.8));
  const sabine = estimateReverberationTime(ROOM, {formula: 'sabine'});
  const eyring = estimateReverberationTime(ROOM, {formula: 'eyring'});
  for (let band = 0; band < 6; band++) {
    // Absolute tolerance 1e-12 seconds for the closed-form result.
    expect(Math.abs(sabine[band] - expectedSabine)).toBeLessThan(1e-12);
    expect(Math.abs(eyring[band] - expectedEyring)).toBeLessThan(1e-12);
    expect(eyring[band]).toBeLessThan(sabine[band]);
  }

  // ISO 9613-1 at 4000 Hz and the reference atmosphere gives 29.666 dB/km.
  const highBandAttenuation = getAirAttenuationCoefficients()[5];
  expect(Math.abs(-10 * Math.log10(Math.exp(-1000 * highBandAttenuation)) - 29.666)).toBeLessThan(
    0.005
  );
  const withAir = estimateReverberationTime(ROOM, {formula: 'eyring', airAbsorption: true});
  const expectedWithAir =
    (diffuseConstant * 320) / (-304 * Math.log(0.8) + 4 * 320 * highBandAttenuation);
  expect(Math.abs(withAir[5] - expectedWithAir)).toBeLessThan(1e-12);
  expect(withAir[5]).toBeLessThan(withAir[0]);
  expect(withAir[0]).toBeLessThan(eyring[0]);
});

test('integrates the remaining squared pressure backwards', () => {
  const decay = computeSchroederDecay(Float32Array.of(1, -2, 2, 0));
  expect(decay[0]).toBe(0);
  // Absolute tolerance 1e-12 dB for energies 9, 8, 4, and 0.
  expect(Math.abs(decay[1] - 10 * Math.log10(8 / 9))).toBeLessThan(1e-12);
  expect(Math.abs(decay[2] - 10 * Math.log10(4 / 9))).toBeLessThan(1e-12);
  expect(decay[3]).toBe(-Infinity);
  expect(() => measureReverberationTime(new Float64Array(16).fill(1), 1000)).toThrow(/-35.*dB/i);
});

test('measures the T30 slope of exponentially decaying seeded noise', () => {
  const sampleRate = 16000;
  const expectedDecay = 1.5;
  let state = 57091;
  const signal = Float64Array.from({length: sampleRate * 3}, (_, sample) => {
    state = (Math.imul(1664525, state) + 1013904223) >>> 0;
    const noise = (state / 2 ** 32) * 2 - 1;
    return noise * 10 ** ((-3 * sample) / (sampleRate * expectedDecay));
  });
  const {reverberationTime, decayRate, fitCorrelation} = measureReverberationTime(
    signal,
    sampleRate
  );
  // Tolerate 3% relative error from the finite noise realization.
  expect(Math.abs(reverberationTime / expectedDecay - 1)).toBeLessThan(0.03);
  expect(Math.abs(decayRate / -40 - 1)).toBeLessThan(0.03);
  expect(Math.abs(fitCorrelation + 1)).toBeLessThan(0.01);
});

test('presets reach their target mid-band Eyring times and keep positions away from walls', () => {
  const presets = [
    [ROOM_PRESETS.studio, 0.25, 0.5],
    [ROOM_PRESETS.smallChamber, 0.8, 1.4],
    [ROOM_PRESETS.concertHall, 1.8, 2.3],
    [ROOM_PRESETS.cathedral, 6, 9]
  ] as const;
  for (const [{room}, minimum, maximum] of presets) {
    // Both the 500 Hz and 1 kHz Eyring estimates must be within the preset's range in seconds.
    const times = estimateReverberationTime(room, {formula: 'eyring'});
    for (const band of [2, 3]) {
      expect(times[band]).toBeGreaterThanOrEqual(minimum);
      expect(times[band]).toBeLessThanOrEqual(maximum);
    }
  }
  for (const {room, sourcePosition, listenerPosition} of Object.values(ROOM_PRESETS)) {
    const dimensions = [room.width, room.depth, room.height];
    for (const position of [sourcePosition, listenerPosition]) {
      for (const [axis, dimension] of dimensions.entries()) {
        expect(position[axis]).toBeGreaterThanOrEqual(1);
        expect(position[axis]).toBeLessThanOrEqual(dimension - 1);
      }
    }
  }
});
