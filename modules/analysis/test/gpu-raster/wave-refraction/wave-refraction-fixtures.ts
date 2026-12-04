// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid/gpu-raster-grid';

/** A north-up grid of square cells. */
export function makeWaveGrid(width: number, height: number, cellSize: number): GPURasterMetadata {
  return makeGPURasterMetadata({width, height, cellSize, origin: [0, height * cellSize]});
}

/**
 * Bed elevation of a beach that shoals toward the east with straight north-south contours. The
 * shoreline is four columns inside the east edge.
 */
export function makePlanarBeach(
  width: number,
  height: number,
  cellSize: number,
  slope: number
): Float32Array {
  const elevation = new Float32Array(width * height);
  for (let row = 0; row < height; row++) {
    for (let column = 0; column < width; column++) {
      elevation[row * width + column] = -slope * (width - 4 - (column + 0.5)) * cellSize;
    }
  }
  return elevation;
}

/** A flat bed with one Gaussian shoal, which focuses waves behind it. */
export function makeShoal(
  width: number,
  height: number,
  cellSize: number,
  depth: number,
  shoalDepth: number
): Float32Array {
  const elevation = new Float32Array(width * height);
  const radius = width / 8;
  for (let row = 0; row < height; row++) {
    for (let column = 0; column < width; column++) {
      const distance = Math.hypot(column + 0.5 - width / 3, row + 0.5 - height / 2);
      const rise = (depth - shoalDepth) * Math.exp(-0.5 * (distance / radius) ** 2);
      elevation[row * width + column] = -depth + rise;
    }
  }
  void cellSize;
  return elevation;
}

/**
 * Wavenumber of linear dispersion by bisection, independent of the solver under test. Because
 * `tanh(x)` is below both 1 and `x`, the root lies above the deep-water and the shallow-water
 * wavenumbers, and it lies below their sum.
 */
export function solveWaveNumberByBisection(angularFrequency: number, depth: number): number {
  const gravity = 9.80665;
  const getResidual = (waveNumber: number) =>
    gravity * waveNumber * Math.tanh(waveNumber * depth) - angularFrequency ** 2;
  const deep = angularFrequency ** 2 / gravity;
  const shallow = angularFrequency / Math.sqrt(gravity * depth);
  let low = Math.max(deep, shallow);
  let high = deep + shallow;
  for (let iteration = 0; iteration < 200; iteration++) {
    const middle = 0.5 * (low + high);
    if (getResidual(middle) < 0) low = middle;
    else high = middle;
  }
  return 0.5 * (low + high);
}

/** A pair of images of waves over a bed, the second `timeLag` seconds after the first. */
export type WaveImagePair = {first: Float32Array; second: Float32Array};

/**
 * Renders a wave train of one period crossing water whose depth depends on the pixel. The phase is
 * integrated along the direction of travel, so the local wavenumber satisfies linear dispersion
 * for the local depth as long as the depth varies along that direction only.
 *
 * `travel` is a unit `[column, row]` vector. `getDepth` receives the distance along it in metres.
 */
export function makeWaveImagePair(options: {
  width: number;
  height: number;
  pixelSize: number;
  period: number;
  travel: [number, number];
  timeLag: number;
  getDepth: (distance: number) => number;
  /** Uniform noise amplitude relative to a wave amplitude of 1. Deterministic. */
  noise?: number;
}): WaveImagePair {
  const {width, height, pixelSize, period, travel, timeLag, getDepth} = options;
  const angularFrequency = (2 * Math.PI) / period;
  const getWaveNumber = (depth: number) => solveWaveNumberByBisection(angularFrequency, depth);
  // Phase as a function of distance along the travel direction, tabulated every quarter pixel.
  const reach = (Math.abs(travel[0]) * width + Math.abs(travel[1]) * height) * pixelSize;
  const spacing = pixelSize / 4;
  const sampleCount = Math.ceil((2 * reach) / spacing) + 2;
  const phases = new Float64Array(sampleCount);
  for (let sample = 1; sample < sampleCount; sample++) {
    const distance = -reach + (sample - 0.5) * spacing;
    phases[sample] = phases[sample - 1] + getWaveNumber(getDepth(distance)) * spacing;
  }
  const getPhase = (distance: number) => {
    const position = (distance + reach) / spacing;
    const low = Math.min(Math.max(Math.floor(position), 0), sampleCount - 2);
    return phases[low] + (position - low) * (phases[low + 1] - phases[low]);
  };
  let state = 0x9e3779b9;
  const getNoise = () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return (state / 0xffffffff - 0.5) * 2 * (options.noise ?? 0);
  };
  const first = new Float32Array(width * height);
  const second = new Float32Array(width * height);
  for (let row = 0; row < height; row++) {
    for (let column = 0; column < width; column++) {
      const distance =
        ((column + 0.5 - width / 2) * travel[0] + (row + 0.5 - height / 2) * travel[1]) * pixelSize;
      const phase = getPhase(distance);
      // A fixed brightness offset, as an image has, on which the waves ride.
      first[row * width + column] = 10 + Math.sin(phase) + getNoise();
      second[row * width + column] = 10 + Math.sin(phase - angularFrequency * timeLag) + getNoise();
    }
  }
  return {first, second};
}
