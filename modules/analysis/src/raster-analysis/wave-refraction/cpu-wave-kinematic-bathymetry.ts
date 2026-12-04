// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {validateCapacity} from '@luma-contributors/analysis/analysis-core';
import {WAVE_GRAVITY} from './wave-dispersion';
import {
  GPU_WAVE_KINEMATIC_BATHYMETRY_DEFAULT_DIRECTIONS,
  GPU_WAVE_KINEMATIC_BATHYMETRY_DEFAULT_WAVELENGTHS,
  GPU_WAVE_KINEMATIC_BATHYMETRY_MAXIMUM_DIRECTIONS,
  GPU_WAVE_KINEMATIC_BATHYMETRY_MAXIMUM_WAVELENGTHS,
  WAVE_KINEMATIC_BATHYMETRY_ID,
  WAVE_KINEMATIC_BATHYMETRY_SLOTS,
  getGPUWaveKinematicBathymetryParameterValues,
  getWaveKinematicBathymetryBinCount,
  getWaveKinematicBathymetryWindowGrid,
  type GPUWaveKinematicBathymetrySettings
} from './wave-kinematic-bathymetry-parameters';

/** Input of {@link computeWaveKinematicBathymetryOnCPU}. */
export type CPUWaveKinematicBathymetryInput = {
  /** The image grid `GPUWaveKinematicBathymetry` would be built with. */
  grid: GPURasterMetadata;
  /** First image, one value per pixel, row-major. NaN marks no data. */
  first: Float32Array;
  /** Validity of the first image, one value per pixel: zero marks no data. */
  firstValidity?: Uint32Array;
  /** Second image, `settings.timeLag` seconds later, on the same grid. */
  second: Float32Array;
  /** Validity of the second image, one value per pixel: zero marks no data. */
  secondValidity?: Uint32Array;
  /** Step between windows in pixels. */
  windowStride: number;
  /** Candidate directions across the half plane. Defaults to 24. */
  directionCount?: number;
  /** Candidate wavelengths. Defaults to 24. */
  wavelengthCount?: number;
  /** The settings `getGPUWaveKinematicBathymetryParameterValues` would pack. */
  settings: GPUWaveKinematicBathymetrySettings;
};

/**
 * Result of {@link computeWaveKinematicBathymetryOnCPU}: the outputs of
 * `GPUWaveKinematicBathymetry`, one value per window.
 */
export type CPUWaveKinematicBathymetryResult = {
  /** Grid of the windows. */
  grid: GPURasterMetadata;
  depth: Float32Array;
  wavelength: Float32Array;
  celerity: Float32Array;
  /** `[column, row]` unit vectors of travel, two values per window. */
  direction: Float32Array;
  quality: Float32Array;
  validity: Uint32Array;
};

/**
 * CPU reference for `GPUWaveKinematicBathymetry`: the same windows, projections, candidate
 * wavenumbers and peak refinement, taking the same settings.
 *
 * What differs from the GPU contributor: sums and trigonometry are evaluated in float64 and
 * rounded to float32 at output, so a window whose two strongest candidates tie to float32
 * precision can pick the other one.
 */
export function computeWaveKinematicBathymetryOnCPU(
  input: CPUWaveKinematicBathymetryInput
): CPUWaveKinematicBathymetryResult {
  const {grid, first, second, firstValidity, secondValidity, settings} = input;
  const windowSize = settings.windowSize;
  const directionCount = input.directionCount ?? GPU_WAVE_KINEMATIC_BATHYMETRY_DEFAULT_DIRECTIONS;
  const wavelengthCount =
    input.wavelengthCount ?? GPU_WAVE_KINEMATIC_BATHYMETRY_DEFAULT_WAVELENGTHS;
  const windowGrid = getWaveKinematicBathymetryWindowGrid(grid, windowSize, input.windowStride);
  if (first.length !== grid.width * grid.height || second.length !== first.length) {
    throw new Error('wave-kinematic-bathymetry images must contain one value per pixel');
  }
  if (
    (firstValidity && firstValidity.length !== first.length) ||
    (secondValidity && secondValidity.length !== first.length)
  ) {
    throw new Error('wave-kinematic-bathymetry validity must contain one value per pixel');
  }
  // The capacities the GPU contributor is constructed with.
  validateCapacity(
    WAVE_KINEMATIC_BATHYMETRY_ID,
    'directionCount',
    directionCount,
    3,
    GPU_WAVE_KINEMATIC_BATHYMETRY_MAXIMUM_DIRECTIONS
  );
  validateCapacity(
    WAVE_KINEMATIC_BATHYMETRY_ID,
    'wavelengthCount',
    wavelengthCount,
    3,
    GPU_WAVE_KINEMATIC_BATHYMETRY_MAXIMUM_WAVELENGTHS
  );
  const parameters = getGPUWaveKinematicBathymetryParameterValues(settings, grid);
  const pixelSize = parameters[WAVE_KINEMATIC_BATHYMETRY_SLOTS.pixelSize];
  const timeLag = parameters[WAVE_KINEMATIC_BATHYMETRY_SLOTS.timeLag];
  const minimumWavelength = parameters[WAVE_KINEMATIC_BATHYMETRY_SLOTS.minimumWavelength];
  const maximumWavelength = parameters[WAVE_KINEMATIC_BATHYMETRY_SLOTS.maximumWavelength];
  const minimumQuality = parameters[WAVE_KINEMATIC_BATHYMETRY_SLOTS.minimumQuality];
  const minimumValidFraction = parameters[WAVE_KINEMATIC_BATHYMETRY_SLOTS.minimumValidFraction];
  const maximumCelerityRatio = parameters[WAVE_KINEMATIC_BATHYMETRY_SLOTS.maximumCelerityRatio];
  const wavelengthRatio = maximumWavelength / minimumWavelength;
  const getWavelength = (position: number) =>
    minimumWavelength * wavelengthRatio ** (position / Math.max(wavelengthCount - 1, 1));

  const binCount = getWaveKinematicBathymetryBinCount(windowSize);
  const taper = Float64Array.from(
    {length: windowSize},
    (_, index) => 0.5 - 0.5 * Math.cos((2 * Math.PI * (index + 0.5)) / windowSize)
  );
  const windowCount = windowGrid.width * windowGrid.height;
  const result: CPUWaveKinematicBathymetryResult = {
    grid: windowGrid,
    depth: new Float32Array(windowCount).fill(Number.NaN),
    wavelength: new Float32Array(windowCount),
    celerity: new Float32Array(windowCount),
    direction: new Float32Array(windowCount * 2),
    quality: new Float32Array(windowCount),
    validity: new Uint32Array(windowCount)
  };
  const firstBins = new Float64Array(binCount);
  const secondBins = new Float64Array(binCount);
  const magnitudes = new Float64Array(wavelengthCount);
  const phases = new Float64Array(wavelengthCount);
  // Per direction: phase advance in radians, peak magnitude, wavelength, quality. The wavelength
  // is negated when the peak is the first or last candidate, which is no peak at all.
  const records = new Float64Array(directionCount * 4);

  const hasPixel = (pixel: number) =>
    Number.isFinite(first[pixel]) &&
    Number.isFinite(second[pixel]) &&
    (!firstValidity || firstValidity[pixel] !== 0) &&
    (!secondValidity || secondValidity[pixel] !== 0);
  // The kernel's threshold, in its float32 arithmetic: the product can round a hair above a
  // whole count, so the count gets that much slack.
  const requiredCount = Math.fround(minimumValidFraction * (windowSize * windowSize));

  for (let windowIndex = 0; windowIndex < windowCount; windowIndex++) {
    const originColumn = (windowIndex % windowGrid.width) * input.windowStride;
    const originRow = Math.floor(windowIndex / windowGrid.width) * input.windowStride;
    const getPixel = (row: number, column: number) =>
      (originRow + row) * grid.width + originColumn + column;
    let weightSum = 0;
    let firstSum = 0;
    let secondSum = 0;
    let validCount = 0;
    // Brightness is measured from the first pixel with data, as on the GPU.
    let firstReference = 0;
    let secondReference = 0;
    for (let row = 0; row < windowSize; row++) {
      for (let column = 0; column < windowSize; column++) {
        const pixel = getPixel(row, column);
        if (!hasPixel(pixel)) continue;
        if (validCount === 0) {
          firstReference = first[pixel];
          secondReference = second[pixel];
        }
        const weight = taper[row] * taper[column];
        weightSum += weight;
        firstSum += weight * (first[pixel] - firstReference);
        secondSum += weight * (second[pixel] - secondReference);
        validCount++;
      }
    }
    if (!(Math.fround(validCount + 0.01) >= requiredCount) || !(weightSum > 0)) continue;
    const firstMean = firstSum / weightSum;
    const secondMean = secondSum / weightSum;

    records.fill(0);
    for (let directionIndex = 0; directionIndex < directionCount; directionIndex++) {
      const angle = (Math.PI * (directionIndex + 0.5)) / directionCount;
      const axisColumn = Math.cos(angle);
      const axisRow = Math.sin(angle);
      firstBins.fill(0);
      secondBins.fill(0);
      let firstVariance = 0;
      let secondVariance = 0;
      let weightSquareSum = 0;
      // How unevenly pixels fall between bins: zero when every pixel lands on one bin.
      let splitSum = 0;
      for (let row = 0; row < windowSize; row++) {
        for (let column = 0; column < windowSize; column++) {
          const pixel = getPixel(row, column);
          if (!hasPixel(pixel)) continue;
          const weight = taper[row] * taper[column];
          const firstValue = weight * (first[pixel] - firstReference - firstMean);
          const secondValue = weight * (second[pixel] - secondReference - secondMean);
          firstVariance += firstValue * firstValue;
          secondVariance += secondValue * secondValue;
          weightSquareSum += weight * weight;
          const position =
            (column + 0.5 - windowSize / 2) * axisColumn +
            (row + 0.5 - windowSize / 2) * axisRow +
            (binCount - 1) / 2;
          const low = Math.floor(position);
          const fraction = position - low;
          splitSum += weight * fraction * (1 - fraction);
          firstBins[low] += (1 - fraction) * firstValue;
          firstBins[low + 1] += fraction * firstValue;
          secondBins[low] += (1 - fraction) * secondValue;
          secondBins[low + 1] += fraction * secondValue;
        }
      }
      // Each image is scaled by its own spread, so the units of brightness cancel.
      const firstSpread = Math.sqrt(firstVariance);
      const secondSpread = Math.sqrt(secondVariance);
      if (!(firstSpread > 0) || !(secondSpread > 0)) continue;
      let peak = 0;
      for (let candidate = 0; candidate < wavelengthCount; candidate++) {
        const phaseStep = (2 * Math.PI * pixelSize) / getWavelength(candidate);
        let firstReal = 0;
        let firstImaginary = 0;
        let secondReal = 0;
        let secondImaginary = 0;
        for (let bin = 0; bin < binCount; bin++) {
          const phase = phaseStep * (bin - (binCount - 1) / 2);
          const cosine = Math.cos(phase);
          const sine = Math.sin(phase);
          firstReal += firstBins[bin] * cosine;
          firstImaginary -= firstBins[bin] * sine;
          secondReal += secondBins[bin] * cosine;
          secondImaginary -= secondBins[bin] * sine;
        }
        firstReal /= firstSpread;
        firstImaginary /= firstSpread;
        secondReal /= secondSpread;
        secondImaginary /= secondSpread;
        // The cross-spectrum: the first transform times the conjugate of the second.
        const real = firstReal * secondReal + firstImaginary * secondImaginary;
        const imaginary = firstImaginary * secondReal - firstReal * secondImaginary;
        // Sharing a pixel between two bins smooths the projection and weakens a wave of this
        // length by this factor, which is at least one half at four pixels per wave.
        const response = 1 - (2 * (1 - Math.cos(phaseStep)) * splitSum) / weightSum;
        magnitudes[candidate] = Math.hypot(real, imaginary) / response;
        phases[candidate] = Math.atan2(imaginary, real);
        if (magnitudes[candidate] > magnitudes[peak]) peak = candidate;
      }
      if (!(magnitudes[peak] > 0)) continue;
      // A spectrum no higher inside the range than at one of its ends has no peak there.
      const isInterior =
        peak > 0 &&
        peak < wavelengthCount - 1 &&
        magnitudes[peak] > magnitudes[0] &&
        magnitudes[peak] > magnitudes[wavelengthCount - 1];
      const offset = getPeakOffset(
        magnitudes[Math.max(peak - 1, 0)],
        magnitudes[peak],
        magnitudes[Math.min(peak + 1, wavelengthCount - 1)],
        isInterior
      );
      const record = directionIndex * 4;
      // A wave train of one frequency advances by the same phase at every candidate near its peak.
      records[record] = phases[peak];
      records[record + 1] = magnitudes[peak];
      records[record + 2] = (isInterior ? 1 : -1) * getWavelength(peak + offset);
      records[record + 3] = Math.min(
        (2 * magnitudes[peak] * weightSquareSum) / (weightSum * weightSum),
        1
      );
    }

    let best = 0;
    for (let directionIndex = 1; directionIndex < directionCount; directionIndex++) {
      if (records[directionIndex * 4 + 1] > records[best * 4 + 1]) best = directionIndex;
    }
    const magnitude = records[best * 4 + 1];
    const quality = records[best * 4 + 3];
    result.quality[windowIndex] = quality;
    // A spectrum still rising at the end of the wavelength range has not resolved the wave.
    if (!(magnitude > 0) || !(quality >= minimumQuality) || !(records[best * 4 + 2] > 0)) continue;
    // The spectrum is symmetric, so the neighbours of the first and last direction wrap.
    const offset = getPeakOffset(
      records[((best + directionCount - 1) % directionCount) * 4 + 1],
      magnitude,
      records[((best + 1) % directionCount) * 4 + 1],
      directionCount >= 3
    );
    const angle = (Math.PI * (best + 0.5 + offset)) / directionCount;
    const phase = records[best * 4];
    const sign = phase < 0 ? -1 : 1;
    const wavelength = records[best * 4 + 2];
    const waveNumber = (2 * Math.PI) / wavelength;
    result.wavelength[windowIndex] = wavelength;
    // The phase is known up to a whole turn. If the wave could have gone the other way round
    // without exceeding its deep-water speed, the images do not say how it moved.
    const deepWaterAdvance = Math.sqrt(WAVE_GRAVITY * waveNumber) * timeLag;
    if (!(2 * Math.PI - Math.abs(phase) > deepWaterAdvance)) continue;
    const celerity = Math.abs(phase) / (waveNumber * timeLag);
    const celerityRatio = (celerity * celerity * waveNumber) / WAVE_GRAVITY;
    result.celerity[windowIndex] = celerity;
    // A wave that did not move has no direction of travel.
    if (phase !== 0) {
      result.direction[windowIndex * 2] = sign * Math.cos(angle);
      result.direction[windowIndex * 2 + 1] = sign * Math.sin(angle);
    }
    if (celerityRatio > 0 && celerityRatio < maximumCelerityRatio) {
      result.depth[windowIndex] = Math.atanh(celerityRatio) / waveNumber;
      result.validity[windowIndex] = 1;
    }
  }
  return result;
}

/** Offset of the vertex of the parabola through three equally spaced samples, within half a step. */
function getPeakOffset(low: number, peak: number, high: number, hasNeighbours: boolean): number {
  const curvature = low - 2 * peak + high;
  if (!hasNeighbours || !(curvature < 0)) return 0;
  return Math.min(Math.max((0.5 * (low - high)) / curvature, -0.5), 0.5);
}
