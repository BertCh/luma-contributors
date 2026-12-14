// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  type ImpulseResponseOptions,
  computeImageSources,
  computeImpulseResponse
} from '@luma-contributors/acoustics/room-acoustics';
import {expect, test} from 'vitest';

const MATERIAL = {name: 'Uniform surface', absorption: [0.2, 0.2, 0.2, 0.2, 0.2, 0.2]} as const;
const OPTIONS: ImpulseResponseOptions = {
  room: {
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
  },
  sourcePosition: [4, 3, 1.1],
  listenerPosition: [6, 4, 1.2],
  sampleRate: 48000,
  speedOfSound: 343,
  airAbsorption: false,
  lateReverberation: false
};

function getPulseCentroid(channel: Float32Array, expectedSample: number): number {
  const leftSample = Math.floor(expectedSample);
  const rightSample = leftSample + 1;
  return leftSample + channel[rightSample] / (channel[leftSample] + channel[rightSample]);
}

test('deposits a direct path with the correct pressure and fractional delay', () => {
  const distance = Math.sqrt(2 ** 2 + 1 ** 2 + 0.1 ** 2);
  const expectedSample = (distance * 48000) / 343;
  const response = computeImpulseResponse({...OPTIONS, maximumReflectionOrder: 0, duration: 0.05});
  const [channel] = response.channels;
  expect(response.imageSourceCount).toBe(1);
  expect(channel.length).toBe(2400);
  expect(Array.from(channel.keys()).filter(sample => channel[sample] !== 0)).toEqual([
    Math.floor(expectedSample),
    Math.ceil(expectedSample)
  ]);
  // Absolute tolerance 1e-6 samples and relative pressure tolerance 1e-6.
  expect(Math.abs(getPulseCentroid(channel, expectedSample) - expectedSample)).toBeLessThan(1e-6);
  expect(
    Math.abs(channel.reduce((sum, pressure) => sum + pressure, 0) * distance - 1)
  ).toBeLessThan(1e-6);
  expect(Math.abs(response.directDelay - distance / 343)).toBeLessThan(1e-12);
});

test('places all six first-order mirror images against their respective walls', () => {
  const images = computeImageSources({...OPTIONS, maximumReflectionOrder: 1, duration: 1});
  const reflections = images.filter(image => image.order === 1);
  expect(reflections).toHaveLength(6);
  const expectedPositions = [
    [-4, 3, 1.1],
    [16, 3, 1.1],
    [4, -3, 1.1],
    [4, 13, 1.1],
    [4, 3, -1.1],
    [4, 3, 6.9]
  ];
  const faces = ['left', 'right', 'front', 'back', 'floor', 'ceiling'] as const;
  for (const [index, face] of faces.entries()) {
    const image = reflections.find(reflection => reflection.reflectionCounts[face] === 1);
    expect(image?.position).toEqual(expectedPositions[index]);
  }
  const earliest = reflections.reduce((first, image) =>
    first.delay < image.delay ? first : image
  );
  const expectedDelay = Math.sqrt(2 ** 2 + 1 ** 2 + (1.1 + 1.2) ** 2) / 343;
  expect(earliest.reflectionCounts.floor).toBe(1);
  // Absolute tolerance 1e-12 seconds and dimensionless pressure gain.
  expect(Math.abs(earliest.delay - expectedDelay)).toBeLessThan(1e-12);
  for (const gain of earliest.bandGains) {
    expect(Math.abs(gain - Math.sqrt(0.8))).toBeLessThan(1e-12);
  }
});

test('multiplies specular pressure by the square root of the retained energy at every hit', () => {
  const options: ImpulseResponseOptions = {
    ...OPTIONS,
    room: {
      ...OPTIONS.room,
      surfaces: {
        ...OPTIONS.room.surfaces,
        left: {...MATERIAL, scattering: 0.25},
        right: {...MATERIAL, scattering: 0.5},
        floor: {...MATERIAL, scattering: 1}
      }
    },
    maximumReflectionOrder: 3,
    duration: 1
  };
  const images = computeImageSources(options);
  const left = images.find(image => image.order === 1 && image.reflectionCounts.left === 1);
  const multiple = images.find(
    image => image.reflectionCounts.left === 2 && image.reflectionCounts.right === 1
  );
  const floor = images.find(image => image.order === 1 && image.reflectionCounts.floor === 1);
  // Absolute pressure tolerance 1e-12. The three-bounce path retains 0.6 × 0.4 × 0.6.
  expect(Math.abs((left?.bandGains[2] ?? NaN) - Math.sqrt(0.6))).toBeLessThan(1e-12);
  expect(Math.abs((multiple?.bandGains[2] ?? NaN) - Math.sqrt(0.6 * 0.4 * 0.6))).toBeLessThan(
    1e-12
  );
  expect(floor?.bandGains[2]).toBe(0);
  expect(images.find(image => image.order === 0)?.bandGains[2]).toBe(1);
});

test('enumerates the integer lattice shell counts through order five', () => {
  let count = 1;
  for (let order = 1; order <= 5; order++) {
    count += 4 * order ** 2 + 2;
    const images = computeImageSources({...OPTIONS, maximumReflectionOrder: order, duration: 2});
    expect(images).toHaveLength(count);
    expect(images.filter(image => image.order === order)).toHaveLength(4 * order ** 2 + 2);
  }
});

test.each([
  0,
  Math.PI / 2
])('matches analytic ear delays at listener azimuth %f', listenerAzimuth => {
  const earSpacing = 0.175;
  const sourcePosition = listenerAzimuth === 0 ? ([4, 4, 1.2] as const) : ([6, 2, 1.2] as const);
  const {channels} = computeImpulseResponse({
    ...OPTIONS,
    sourcePosition,
    maximumReflectionOrder: 0,
    duration: 0.05,
    channelCount: 2,
    earSpacing,
    listenerAzimuth
  });
  const leftSample = ((2 - earSpacing / 2) * 48000) / 343;
  const rightSample = ((2 + earSpacing / 2) * 48000) / 343;
  expect(channels).toHaveLength(2);
  const difference =
    getPulseCentroid(channels[1], rightSample) - getPulseCentroid(channels[0], leftSample);
  // Absolute tolerance 1e-6 samples.
  expect(Math.abs(difference - (earSpacing * 48000) / 343)).toBeLessThan(1e-6);
});

test('validates room coordinates and clips paths to the requested duration', () => {
  expect(() => computeImageSources({...OPTIONS, sourcePosition: [0, 3, 1.1]})).toThrow(
    /sourcePosition/
  );
  expect(() => computeImpulseResponse({...OPTIONS, listenerPosition: [6, 4, 4]})).toThrow(
    /listenerPosition/
  );
  expect(() =>
    computeImpulseResponse({...OPTIONS, listenerPosition: [0.01, 4, 1.2], channelCount: 2})
  ).toThrow(/listenerPosition/);
  expect(
    computeImageSources({...OPTIONS, maximumReflectionOrder: 5, duration: 0.001})
  ).toHaveLength(0);
});

test('uses half the energy attenuation coefficient for direct-path pressure', () => {
  const options: ImpulseResponseOptions = {
    ...OPTIONS,
    room: {...OPTIONS.room, width: 20},
    sourcePosition: [2, 4, 2],
    listenerPosition: [18, 4, 2],
    sampleRate: 16000,
    speedOfSound: 320,
    duration: 0.2,
    airAbsorption: true,
    maximumReflectionOrder: 0
  };
  const [channel] = computeImpulseResponse(options).channels;
  // DC and Nyquist receive the lowest and highest band gains respectively. The only
  // arrival is at the even sample 800, so both pressure transforms have positive sign.
  const lowestGain = channel.reduce((sum, pressure) => sum + pressure, 0);
  const highestGain = channel.reduce(
    (sum, pressure, sample) => sum + (sample % 2 ? -pressure : pressure),
    0
  );
  const lowestExpected = 10 ** ((-0.44 * 16) / (1000 * 20)) / 16;
  const highestExpected = 10 ** ((-29.666 * 16) / (1000 * 20)) / 16;
  // Relative tolerance 1e-6 for Float32 PCM gains.
  expect(Math.abs(lowestGain / lowestExpected - 1)).toBeLessThan(1e-6);
  expect(Math.abs(highestGain / highestExpected - 1)).toBeLessThan(1e-6);
});

test('parameter regression selects the default order from the mixing and crossfade times', () => {
  const options = {...OPTIONS, duration: 1};
  const expectedOrder = Math.ceil((343 * (Math.sqrt(320) / 1000 + 0.02)) / 4) + 1;
  const images = computeImageSources(options);
  expect(Math.max(...images.map(image => image.order))).toBe(expectedOrder);
  expect(images).toEqual(computeImageSources({...options, maximumReflectionOrder: expectedOrder}));
});
