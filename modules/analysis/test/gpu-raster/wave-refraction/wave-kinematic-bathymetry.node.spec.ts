// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {
  computeWaveKinematicBathymetryOnCPU,
  getDeepWaterWavelength,
  getGPUWaveKinematicBathymetryParameterValues,
  getWaveKinematicBathymetryWindowGrid,
  getWaveNumber,
  GPU_WAVE_KINEMATIC_BATHYMETRY_PARAMETER_LENGTH
} from '../../../src/raster-analysis/wave-refraction/index';
import {
  makeWaveGrid,
  makeWaveImagePair,
  solveWaveNumberByBisection
} from './wave-refraction-fixtures';

const PIXEL = 10;
const LAG = 1.005;

it('packs parameters and derives the window grid', () => {
  const grid = makeWaveGrid(200, 136, PIXEL);
  const values = getGPUWaveKinematicBathymetryParameterValues({timeLag: LAG, windowSize: 64}, grid);
  expect(values).toHaveLength(GPU_WAVE_KINEMATIC_BATHYMETRY_PARAMETER_LENGTH);
  expect(Array.from(values.subarray(0, 7))).toEqual(
    [PIXEL, LAG, 60, 320, 0.05, 0.9, 0.9].map(Math.fround)
  );
  const windows = getWaveKinematicBathymetryWindowGrid(grid, 64, 16);
  expect([windows.width, windows.height]).toEqual([9, 5]);
  // Each window cell is one stride wide and centred on its window.
  expect(windows.affine).toEqual([160, 0, grid.affine[2] + 240, 0, -160, grid.affine[5] - 240]);
});

it('rejects settings the kernels cannot honour', () => {
  const grid = makeWaveGrid(128, 128, PIXEL);
  const pack = (settings: object) =>
    getGPUWaveKinematicBathymetryParameterValues({timeLag: LAG, windowSize: 64, ...settings}, grid);
  expect(() => pack({timeLag: 0})).toThrow(/timeLag/);
  expect(() => pack({windowSize: 8})).toThrow(/windowSize/);
  expect(() => pack({minimumWavelength: 30})).toThrow(/minimumWavelength/);
  expect(() => pack({maximumWavelength: 900})).toThrow(/maximumWavelength/);
  expect(() => pack({maximumCelerityRatio: 1})).toThrow(/maximumCelerityRatio/);
  // A lag that rounds to zero in float32, and two limits that round to one value.
  expect(() => pack({timeLag: 1e-50})).toThrow(/timeLag/);
  expect(() => pack({minimumWavelength: 100, maximumWavelength: 100.0000001})).toThrow(
    /maximumWavelength must exceed/
  );
  expect(() => getWaveKinematicBathymetryWindowGrid(grid, 64, 80)).toThrow(/windowStride/);
  expect(() => getWaveKinematicBathymetryWindowGrid(makeWaveGrid(40, 128, PIXEL), 64, 16)).toThrow(
    /one window/
  );
});

it('recovers wavelength, direction, celerity and depth of a plane wave over a flat bed', () => {
  const grid = makeWaveGrid(96, 96, PIXEL);
  for (const [period, depth, bearing] of [
    [10, 6, 20],
    [12, 10, 140],
    [11, 5, 265],
    [14, 15, 330],
    [8, 8, 75]
  ]) {
    const angle = (bearing * Math.PI) / 180;
    const travel: [number, number] = [Math.cos(angle), Math.sin(angle)];
    const images = makeWaveImagePair({
      width: 96,
      height: 96,
      pixelSize: PIXEL,
      period,
      travel,
      timeLag: LAG,
      getDepth: () => depth
    });
    const result = computeWaveKinematicBathymetryOnCPU({
      grid,
      ...images,
      windowStride: 16,
      settings: {timeLag: LAG, windowSize: 64}
    });
    const waveNumber = getWaveNumber((2 * Math.PI) / period, depth);
    for (let windowIndex = 0; windowIndex < result.validity.length; windowIndex++) {
      const label = `T=${period} h=${depth} bearing=${bearing} window=${windowIndex}`;
      expect(result.validity[windowIndex], label).toBe(1);
      expect(result.quality[windowIndex], label).toBeGreaterThan(0.45);
      expect(
        Math.abs(result.wavelength[windowIndex] * waveNumber - 2 * Math.PI) / (2 * Math.PI),
        label
      ).toBeLessThan(0.02);
      const cosine =
        result.direction[windowIndex * 2] * travel[0] +
        result.direction[windowIndex * 2 + 1] * travel[1];
      // Within two degrees, and with the right sense of travel.
      expect(cosine, label).toBeGreaterThan(Math.cos((2 * Math.PI) / 180));
      const celerity = (2 * Math.PI) / period / waveNumber;
      expect(Math.abs(result.celerity[windowIndex] - celerity) / celerity, label).toBeLessThan(
        0.02
      );
      expect(Math.abs(result.depth[windowIndex] - depth) / depth, label).toBeLessThan(0.06);
    }
  }
});

it('reports wavelength and direction but no depth in deep water', () => {
  const period = 9;
  const images = makeWaveImagePair({
    width: 80,
    height: 80,
    pixelSize: PIXEL,
    period,
    travel: [0.8, -0.6],
    timeLag: LAG,
    getDepth: () => 200
  });
  const result = computeWaveKinematicBathymetryOnCPU({
    grid: makeWaveGrid(80, 80, PIXEL),
    ...images,
    windowStride: 16,
    settings: {timeLag: LAG, windowSize: 64}
  });
  for (let windowIndex = 0; windowIndex < result.validity.length; windowIndex++) {
    expect(result.validity[windowIndex]).toBe(0);
    expect(Number.isNaN(result.depth[windowIndex])).toBe(true);
    expect(result.wavelength[windowIndex] / getDeepWaterWavelength(period)).toBeCloseTo(1, 1);
    expect(result.direction[windowIndex * 2]).toBeGreaterThan(0.75);
    expect(result.direction[windowIndex * 2 + 1]).toBeLessThan(-0.55);
  }
});

it('follows a sloping bed', () => {
  const width = 400;
  const height = 80;
  // Depth falls from 20 m at the west edge to 2 m at the east edge; waves travel east.
  const getDepthAt = (distance: number) => 11 - (distance / (width * PIXEL)) * 18;
  // The synthetic waves are the oracle, so their wavenumber must satisfy dispersion where the
  // water is shallowest.
  const shallowWaveNumber = solveWaveNumberByBisection((2 * Math.PI) / 12, 2);
  expect(
    (9.80665 * shallowWaveNumber * Math.tanh(shallowWaveNumber * 2)) / ((2 * Math.PI) / 12) ** 2
  ).toBeCloseTo(1, 10);
  const images = makeWaveImagePair({
    width,
    height,
    pixelSize: PIXEL,
    period: 12,
    travel: [1, 0],
    timeLag: LAG,
    getDepth: getDepthAt,
    // Phase noise passes to depth amplified: a 5% celerity error is about 15% of depth here.
    noise: 0.2
  });
  const result = computeWaveKinematicBathymetryOnCPU({
    grid: makeWaveGrid(width, height, PIXEL),
    ...images,
    windowStride: 16,
    settings: {timeLag: LAG, windowSize: 48}
  });
  let resolved = 0;
  for (let windowIndex = 0; windowIndex < result.validity.length; windowIndex++) {
    const column = windowIndex % result.grid.width;
    const depth = getDepthAt((column * 16 + 24 - width / 2) * PIXEL);
    // Deeper than about a fifth of the wavelength the celerity no longer feels the bed.
    if (depth > 14) continue;
    expect(result.validity[windowIndex], `column ${column}`).toBe(1);
    expect(Math.abs(result.depth[windowIndex] - depth) / depth, `column ${column}`).toBeLessThan(
      0.12
    );
    resolved++;
  }
  expect(resolved).toBeGreaterThan(30);
});

it('rejects noise and windows without enough data', () => {
  const width = 128;
  const height = 64;
  const noise = makeWaveImagePair({
    width,
    height,
    pixelSize: PIXEL,
    period: 10,
    travel: [1, 0],
    timeLag: LAG,
    getDepth: () => 8,
    noise: 400
  });
  const grid = makeWaveGrid(width, height, PIXEL);
  const settings = {timeLag: LAG, windowSize: 64};
  const noisy = computeWaveKinematicBathymetryOnCPU({grid, ...noise, windowStride: 32, settings});
  expect(Array.from(noisy.validity)).toEqual([0, 0, 0]);
  expect(Math.max(...noisy.quality)).toBeLessThan(0.05);
  expect(Array.from(noisy.wavelength)).toEqual([0, 0, 0]);

  const clean = makeWaveImagePair({
    width,
    height,
    pixelSize: PIXEL,
    period: 10,
    travel: [1, 0],
    timeLag: LAG,
    getDepth: () => 8
  });
  // No data east of column 100: the last window, columns 64 to 127, keeps 36 of its 64 columns.
  for (let row = 0; row < height; row++) {
    for (let column = 100; column < width; column++) clean.first[row * width + column] = Number.NaN;
  }
  const masked = computeWaveKinematicBathymetryOnCPU({grid, ...clean, windowStride: 32, settings});
  expect(Array.from(masked.validity)).toEqual([1, 1, 0]);
  expect(masked.quality[2]).toBe(0);
  expect(masked.wavelength[2]).toBe(0);
  expect(Number.isNaN(masked.depth[2])).toBe(true);
  const lenient = computeWaveKinematicBathymetryOnCPU({
    grid,
    ...clean,
    windowStride: 32,
    settings: {...settings, minimumValidFraction: 0.5}
  });
  expect(Array.from(lenient.validity)).toEqual([1, 1, 1]);
  expect(Math.abs(lenient.depth[2] - 8) / 8).toBeLessThan(0.15);
});

it('reports nothing for a wave outside the candidate wavelengths', () => {
  const grid = makeWaveGrid(96, 96, PIXEL);
  // A 14 s wave over 15 m is 161 m long: inside the default range, outside one that ends at 120 m.
  const images = makeWaveImagePair({
    width: 96,
    height: 96,
    pixelSize: PIXEL,
    period: 14,
    travel: [1, 0],
    timeLag: LAG,
    getDepth: () => 15
  });
  const settings = {timeLag: LAG, windowSize: 64};
  const inside = computeWaveKinematicBathymetryOnCPU({grid, ...images, windowStride: 32, settings});
  const outside = computeWaveKinematicBathymetryOnCPU({
    grid,
    ...images,
    windowStride: 32,
    settings: {...settings, maximumWavelength: 120}
  });
  expect(Array.from(inside.validity)).toEqual([1, 1, 1, 1]);
  expect(Array.from(outside.validity)).toEqual([0, 0, 0, 0]);
  expect(Array.from(outside.wavelength)).toEqual([0, 0, 0, 0]);
  expect(Array.from(outside.direction)).toEqual(new Array(8).fill(0));
  // The quality still says the window held a strong signal.
  expect(Math.min(...outside.quality)).toBeGreaterThan(0.05);
});

it('reports no motion when the lag is too long to tell which way the wave went', () => {
  const grid = makeWaveGrid(64, 64, PIXEL);
  const period = 10;
  const depth = 6;
  const run = (timeLag: number) =>
    computeWaveKinematicBathymetryOnCPU({
      grid,
      ...makeWaveImagePair({
        width: 64,
        height: 64,
        pixelSize: PIXEL,
        period,
        travel: [1, 0],
        timeLag,
        getDepth: () => depth
      }),
      windowStride: 64,
      settings: {timeLag, windowSize: 64}
    });
  // A lag of three quarters of the period: the phase advance of 3 pi / 2 reads as -pi / 2, a slow
  // wave going the other way. Both readings are slower than the deep-water speed.
  const aliased = run(7.5);
  expect(aliased.validity[0]).toBe(0);
  expect(Number.isNaN(aliased.depth[0])).toBe(true);
  expect(aliased.celerity[0]).toBe(0);
  expect(Array.from(aliased.direction)).toEqual([0, 0]);
  // The wavelength does not depend on the lag and is still reported.
  const waveNumber = getWaveNumber((2 * Math.PI) / period, depth);
  expect(aliased.wavelength[0] * waveNumber).toBeCloseTo(2 * Math.PI, 1);
  // The same sea a second apart is unambiguous.
  const short = run(LAG);
  expect(short.validity[0]).toBe(1);
  expect(short.direction[0]).toBeGreaterThan(0.99);
  expect(Math.abs(short.depth[0] - depth) / depth).toBeLessThan(0.06);
});

it('gives no direction to a wave that did not move', () => {
  const images = makeWaveImagePair({
    width: 64,
    height: 64,
    pixelSize: PIXEL,
    period: 10,
    travel: [0, 1],
    timeLag: LAG,
    getDepth: () => 8
  });
  const result = computeWaveKinematicBathymetryOnCPU({
    grid: makeWaveGrid(64, 64, PIXEL),
    first: images.first,
    second: images.first,
    windowStride: 64,
    settings: {timeLag: LAG, windowSize: 64}
  });
  // The nearest candidate direction is 3.75 degrees off the wave, which costs some quality.
  expect(result.quality[0]).toBeGreaterThan(0.5);
  expect(result.wavelength[0]).toBeGreaterThan(0);
  expect(result.celerity[0]).toBe(0);
  expect(Array.from(result.direction)).toEqual([0, 0]);
  expect(result.validity[0]).toBe(0);
});

it('gives a pure wave full quality wherever its pixels fall between projection bins', () => {
  // A wave five pixels long along the rows, moved one row. In a window of odd side every pixel
  // lands half way between two bins, which without correction costs a third of the quality.
  for (const size of [64, 65]) {
    const first = new Float32Array(size * size);
    const second = new Float32Array(size * size);
    for (let row = 0; row < size; row++) {
      for (let column = 0; column < size; column++) {
        first[row * size + column] = Math.cos((2 * Math.PI * row) / 5);
        second[row * size + column] = Math.cos((2 * Math.PI * (row - 1)) / 5);
      }
    }
    const result = computeWaveKinematicBathymetryOnCPU({
      grid: makeWaveGrid(size, size, 1),
      first,
      second,
      windowStride: size,
      directionCount: 3,
      wavelengthCount: 3,
      settings: {
        timeLag: 0.1,
        windowSize: size,
        minimumWavelength: 4,
        maximumWavelength: 6.25
      }
    });
    expect(result.quality[0], `window ${size}`).toBeGreaterThan(0.97);
    expect(result.wavelength[0], `window ${size}`).toBeCloseTo(5, 1);
  }
});

it('admits a window that holds exactly the required share of pixels', () => {
  const size = 80;
  const images = makeWaveImagePair({
    width: size,
    height: size,
    pixelSize: PIXEL,
    period: 10,
    travel: [0, 1],
    timeLag: LAG,
    getDepth: () => 8
  });
  // 3840 of 6400 pixels: exactly 60%. In float32 0.6 * 6400 is a hair over 3840.
  const mask = (keep: number) => {
    const first = images.first.slice();
    for (let pixel = keep; pixel < size * size; pixel++) first[pixel] = Number.NaN;
    return computeWaveKinematicBathymetryOnCPU({
      grid: makeWaveGrid(size, size, PIXEL),
      first,
      second: images.second,
      windowStride: size,
      settings: {timeLag: LAG, windowSize: size, minimumValidFraction: 0.6}
    });
  };
  expect(mask(3840).quality[0]).toBeGreaterThan(0);
  expect(mask(3839).quality[0]).toBe(0);
});

it('takes no data from a validity mask as well as from NaN', () => {
  const size = 64;
  const images = makeWaveImagePair({
    width: size,
    height: size,
    pixelSize: PIXEL,
    period: 10,
    travel: [1, 0],
    timeLag: LAG,
    getDepth: () => 8
  });
  const input = {
    grid: makeWaveGrid(size, size, PIXEL),
    ...images,
    windowStride: size,
    settings: {timeLag: LAG, windowSize: size}
  };
  expect(computeWaveKinematicBathymetryOnCPU(input).validity[0]).toBe(1);
  // Every pixel holds a finite value and the mask says none of them is data.
  const masked = computeWaveKinematicBathymetryOnCPU({
    ...input,
    secondValidity: new Uint32Array(size * size)
  });
  expect(masked.validity[0]).toBe(0);
  expect(masked.quality[0]).toBe(0);
  expect(() =>
    computeWaveKinematicBathymetryOnCPU({...input, firstValidity: new Uint32Array(3)})
  ).toThrow(/validity/);
  expect(() => computeWaveKinematicBathymetryOnCPU({...input, directionCount: 0})).toThrow(
    /directionCount/
  );
  expect(() => computeWaveKinematicBathymetryOnCPU({...input, wavelengthCount: 2.5})).toThrow(
    /wavelengthCount/
  );
});

it('is unmoved by the level and the scale of brightness', () => {
  const size = 64;
  const images = makeWaveImagePair({
    width: size,
    height: size,
    pixelSize: PIXEL,
    period: 10,
    travel: [1, 0],
    timeLag: LAG,
    getDepth: () => 8
  });
  const run = (scale: number, level: number) =>
    computeWaveKinematicBathymetryOnCPU({
      grid: makeWaveGrid(size, size, PIXEL),
      first: images.first.map(value => (value - 10) * scale + level),
      second: images.second.map(value => (value - 10) * scale + level),
      windowStride: size,
      settings: {timeLag: LAG, windowSize: size}
    });
  const reference = run(1, 0);
  for (const [scale, level] of [
    [1e-13, 0],
    [1e9, 0],
    [1, 1000]
  ]) {
    const result = run(scale, level);
    expect(result.validity[0], `scale ${scale} level ${level}`).toBe(1);
    expect(result.quality[0], `scale ${scale} level ${level}`).toBeCloseTo(reference.quality[0], 3);
    expect(result.depth[0], `scale ${scale} level ${level}`).toBeCloseTo(reference.depth[0], 2);
  }
});
