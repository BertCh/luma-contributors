// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core';
import {expect, it, vi} from 'vitest';
import {
  createNeuralGlobeSource,
  formatNeuralGlobePosition,
  getNeuralGlobeSample,
  normalizeNeuralGlobePosition
} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/raster/neural-globe/neural-globe-field';
import {
  createNeuralGlobeFrames,
  createNeuralGlobePlaybackDecoder
} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/raster/neural-globe/neural-globe-stream';
import {measureActiveScene} from '../../../../examples/deck/spatial-analysis-showcase/src/shell/story-engine';
import {
  decodeNeuralGlobePlaybackReference,
  getNeuralGlobePlaybackSourceReference,
  makeNeuralGlobeBiasSlice
} from './neural-globe-playback-reference';
import {decodeNeuralGlobeReference} from './neural-globe-reference';

it('validates the requested sequence before accessing a GPU', async () => {
  const unavailableDevice = {} as Device;
  for (const startFrameIndex of [-1, 5, 0.5, NaN]) {
    expect(() => createNeuralGlobeFrames(unavailableDevice, {startFrameIndex})).toThrow(
      'neural-globe startFrameIndex must be an integer in [0, 4]'
    );
  }
  for (const frameCount of [0, 3, 1.5, NaN]) {
    expect(() =>
      createNeuralGlobeFrames(unavailableDevice, {startFrameIndex: 3, frameCount})
    ).toThrow('neural-globe frameCount must be an integer in [1, 2]');
  }
  const aborted = new Error('scene closed');
  const frames = createNeuralGlobeFrames(unavailableDevice, {
    startFrameIndex: 4,
    signal: AbortSignal.abort(aborted)
  });
  await expect(frames.next()).rejects.toBe(aborted);
});

it('samples the analytic field at north-first area centers and advances the wave phase', () => {
  const first = createNeuralGlobeSource(0);
  const later = createNeuralGlobeSource(2);
  expect(first).toHaveLength(1152);
  // Column 0 and row 0 sit at 1/96 and 1/48 of their respective wave cycles.
  expect(first[0]).toBe(
    Math.fround(
      0.48 * Math.sin(Math.PI / 48) + 0.3 * Math.cos(Math.PI / 24) + 0.14 * Math.cos(Math.PI / 16)
    )
  );
  // At tick 2, the longitudinal wave has moved by 1/12 of a cycle and the diagonal by 1/24.
  expect(later[0]).toBe(
    Math.fround(
      0.48 * Math.sin((-7 * Math.PI) / 48) +
        0.3 * Math.cos(Math.PI / 24) +
        0.14 * Math.cos(-Math.PI / 48)
    )
  );
  // Just south of the equator, the same longitude has the opposite latitudinal contribution.
  expect(first[12 * 48]).toBe(
    Math.fround(
      0.48 * Math.sin(Math.PI / 48) - 0.3 * Math.cos(Math.PI / 24) - 0.14 * Math.cos(Math.PI / 16)
    )
  );
});

it('selects the displayed cells beside the seam and honors raster bounds and validity', () => {
  const source = Float32Array.from({length: 1152}, (_, index) => index);
  const fields = {
    source,
    decoded: source.map(value => value - 0.5),
    absoluteError: new Float32Array(1152).fill(0.5),
    validity: new Uint32Array(1152).fill(1)
  };
  fields.validity[552] = 0;
  expect(getNeuralGlobeSample(fields, [-3.5, 3])).toEqual({
    center: [-3.5, 3],
    source: 551,
    decoded: 550.5,
    absoluteError: 0.5
  });
  expect(getNeuralGlobeSample(fields, [0, 3])).toEqual({
    center: [3.5, 3],
    source: 552,
    decoded: null,
    absoluteError: null
  });
  expect(getNeuralGlobeSample(fields, [3.5, -3])?.source).toBe(600);
  expect(getNeuralGlobeSample(fields, [-168, -72])?.source).toBe(1104);
  expect(getNeuralGlobeSample(fields, [0, 71.99999999999999])).toMatchObject({
    center: [3.5, 69],
    source: 24,
    decoded: 23.5
  });
  expect(getNeuralGlobeSample(fields, [167.99999999999997, 69])).toMatchObject({
    center: [164.5, 69],
    source: 47,
    decoded: 46.5
  });
  expect(getNeuralGlobeSample(fields, [168, 0])).toBeNull();
  expect(getNeuralGlobeSample(fields, [0, 72])).toBeNull();
  expect(getNeuralGlobeSample(fields, [NaN, 0])).toBeNull();
});

it('keeps fractional restored frame options and clamps to the first and last frames', () => {
  expect([-1.5, 0, 1.5, 4, 5.1, NaN, Infinity].map(normalizeNeuralGlobePosition)).toEqual([
    0, 0, 1.5, 4, 4, 0, 0
  ]);
  expect(normalizeNeuralGlobePosition(1.00000001)).toBe(1);
  expect(normalizeNeuralGlobePosition(1 + 2 ** -23)).toBe(1 + 2 ** -23);
  expect(normalizeNeuralGlobePosition(1.23)).toBe(Math.fround(1.23));
  expect([0, 1.5, 4].map(formatNeuralGlobePosition)).toEqual(['1', '2.50', '5']);
  const fractionalSource = createNeuralGlobeSource(1.25)[0];
  expect(fractionalSource).toBeCloseTo(getNeuralGlobePlaybackSourceReference(0, 0, 1.25), 7);
  expect(fractionalSource).not.toBe(createNeuralGlobeSource(1)[0]);
  expect(fractionalSource).not.toBe(createNeuralGlobeSource(2)[0]);
});

it('refuses invalid playback intervals before accessing a GPU', async () => {
  const createBuffer = vi.fn();
  const playback = createNeuralGlobePlaybackDecoder({createBuffer} as unknown as Device);
  const encoded = makeNeuralGlobeBiasSlice(-1, 2);
  const lower = {frameIndex: 1, encoded};
  const upper = {frameIndex: 2, encoded};
  for (const position of [0.5, 2.5, NaN, Infinity]) {
    await expect(playback.decode(lower, upper, position)).rejects.toThrow(
      'raster-neural-tile-codec temporal.parameters must hold finite float32 lowerTime <= time <= upperTime with a finite positive normal interval'
    );
  }
  await expect(playback.decode(lower, lower, 1)).rejects.toThrow('finite positive normal interval');
  playback.destroy();
  await expect(playback.decode(lower, upper, 1.25)).resolves.toBeUndefined();
  expect(createBuffer).not.toHaveBeenCalled();
});

it('refuses short or oversized model and validity packets before accessing a GPU', async () => {
  const createBuffer = vi.fn();
  const playback = createNeuralGlobePlaybackDecoder({createBuffer} as unknown as Device);
  const encoded = makeNeuralGlobeBiasSlice(-1, 2);
  const lower = {frameIndex: 1, encoded};
  const upper = {frameIndex: 2, encoded};
  for (const [property, wordCount] of [
    ['models', 6],
    ['validity', 36]
  ] as const) {
    for (const length of [wordCount - 1, wordCount + 1]) {
      const malformed = {...encoded, [property]: new Uint32Array(length)};
      await expect(playback.decode({...lower, encoded: malformed}, upper, 1.25)).rejects.toThrow(
        `neural-globe-playback lower.encoded.${property} must have ${wordCount} rows`
      );
      await expect(playback.decode(lower, {...upper, encoded: malformed}, 1.25)).rejects.toThrow(
        `neural-globe-playback upper.encoded.${property} must have ${wordCount} rows`
      );
    }
  }
  expect(createBuffer).not.toHaveBeenCalled();
  playback.destroy();
});

it('checks the playback oracle on asymmetric weights, the tile seam and disjoint validity', () => {
  const lower = makeNeuralGlobeBiasSlice(-1, 2, 0);
  const upper = makeNeuralGlobeBiasSlice(4, -2, 1);
  // At the seam the lower predictions are 1/4 and 3/4, and the upper ones are 3/2 and 1/2.
  expect(decodeNeuralGlobePlaybackReference(lower, upper, 0.25, -3.5, 3)).toBeCloseTo(9 / 16, 12);
  expect(decodeNeuralGlobePlaybackReference(lower, upper, 0.25, 3.5, 3)).toBeCloseTo(11 / 16, 12);
  expect(decodeNeuralGlobePlaybackReference(lower, upper, 0.25, -164.5, 69)).toBeNaN();
  expect(decodeNeuralGlobePlaybackReference(lower, upper, 0.25, -157.5, 69)).toBeNaN();
  expect(decodeNeuralGlobePlaybackReference(lower, upper, 0, -157.5, 69)).toBe(-1);
  expect(decodeNeuralGlobePlaybackReference(lower, upper, 1, -164.5, 69)).toBe(4);
});

it('does not allocate a timing fence for a scene with no graphs', async () => {
  const createBuffer = vi.fn();
  const measurement = await measureActiveScene({
    gpuDevice: {createBuffer} as unknown as Device,
    activeInstance: {
      getCompiledGraphs: () => [],
      encode() {},
      getLayers: () => [],
      destroy() {}
    }
  });
  expect(measurement).toBeNull();
  expect(createBuffer).not.toHaveBeenCalled();
});

it('honors an explicit replay opt-out without consulting execution graphs', async () => {
  const createBuffer = vi.fn();
  const getCompiledGraphs = vi.fn();
  const measurement = await measureActiveScene({
    gpuDevice: {createBuffer} as unknown as Device,
    activeInstance: {
      getCompiledGraphs,
      getTimingGraphs: () => [],
      encode() {},
      getLayers: () => [],
      destroy() {}
    }
  });
  expect(measurement).toBeNull();
  expect(createBuffer).not.toHaveBeenCalled();
  expect(getCompiledGraphs).not.toHaveBeenCalled();
});

it('decodes signed bias bytes at both sides of a feathered overlap', () => {
  // West bias = −1, east bias = 2. The third word holds the bias in byte lane 2.
  const encoded = {
    models: Uint32Array.of(0x3f800000, 0, 0x00810000, 0x40000000, 0, 0x007f0000),
    validity: new Uint32Array(36).fill(0xffffffff)
  };
  expect(decodeNeuralGlobeReference(encoded, -24.5, 3)).toBe(-1);
  expect(decodeNeuralGlobeReference(encoded, 24.5, 3)).toBe(2);
  // Centers straddling longitude zero have eastern fractions 5/12 and 7/12.
  expect(decodeNeuralGlobeReference(encoded, -3.5, 3)).toBeCloseTo(0.25, 12);
  expect(decodeNeuralGlobeReference(encoded, 3.5, 3)).toBeCloseTo(0.75, 12);
  encoded.validity[17] &= ~(1 << 8);
  expect(decodeNeuralGlobeReference(encoded, 3.5, 3)).toBeNaN();
});
