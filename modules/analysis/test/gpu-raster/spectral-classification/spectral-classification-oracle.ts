// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterSpectralClassificationMethod} from '../../../src/raster-analysis/spectral-classification/index';

export const NO_CLASS = 0xffffffff;

export type SpectralClassificationFixture = {
  width: number;
  height: number;
  zones: Uint32Array;
  classCount: number;
  bands: readonly {
    values: Float32Array | Uint32Array;
    validity?: Uint32Array;
    scale?: number;
    offset?: number;
    noDataValue?: number;
  }[];
};

/** Independent binary64 angle via the exterior-product norm and signed dot product. */
function angleBetween(first: readonly number[], second: readonly number[]): number {
  if (!first.some(value => value !== 0) || !second.some(value => value !== 0)) return NaN;
  const dot = first.reduce((sum, value, index) => sum + value * second[index], 0);
  const minors = first.flatMap((value, index) =>
    second.slice(index + 1).map((other, offset) => {
      const later = index + 1 + offset;
      return value * other - first[later] * second[index];
    })
  );
  return Math.atan2(Math.hypot(...minors), dot);
}

export function classifySpectraOnCPU(
  {zones, classCount, bands}: SpectralClassificationFixture,
  method: GPURasterSpectralClassificationMethod
) {
  const spectra = Array.from(zones, (_, cellIndex) =>
    bands.map(({values, validity, noDataValue, scale = 1, offset = 0}) => {
      const value = values[cellIndex];
      const storedNoData =
        values instanceof Float32Array && noDataValue !== undefined
          ? Math.fround(noDataValue)
          : noDataValue;
      return validity?.[cellIndex] === 0 || value === storedNoData || !Number.isFinite(value)
        ? NaN
        : value * scale + offset;
    })
  );
  const accepted = spectra.map(spectrum => spectrum.every(Number.isFinite));
  const training = Array.from({length: classCount}, (_, classIndex) =>
    spectra.filter((_, cellIndex) => zones[cellIndex] === classIndex && accepted[cellIndex])
  );
  const centroids = training.map(samples =>
    bands.map(
      (_, bandIndex) =>
        samples.reduce((sum, spectrum) => sum + spectrum[bandIndex], 0) / samples.length
    )
  );
  const labels = spectra.map(() => NO_CLASS);
  const distance = spectra.map(() => NaN);
  let invalidCount = 0;
  let unresolvedCount = 0;
  for (const [cellIndex, spectrum] of spectra.entries()) {
    if (!accepted[cellIndex]) {
      invalidCount++;
      continue;
    }
    let bestDistance = Infinity;
    for (const [classIndex, centroid] of centroids.entries()) {
      if (training[classIndex].length === 0) continue;
      const score =
        method === 'spectral-angle'
          ? angleBetween(spectrum, centroid)
          : Math.hypot(...spectrum.map((value, bandIndex) => value - centroid[bandIndex]));
      if (score < bestDistance) {
        bestDistance = score;
        labels[cellIndex] = classIndex;
        distance[cellIndex] = score;
      }
    }
    if (labels[cellIndex] === NO_CLASS) unresolvedCount++;
  }
  return {
    labels,
    distance,
    validity: labels.map(label => Number(label !== NO_CLASS)),
    mean: centroids.flat(),
    classCounts: training.map(samples => samples.length),
    invalidCount,
    unresolvedCount
  };
}

export const MIXED_SPECTRA: SpectralClassificationFixture = {
  width: 4,
  height: 3,
  classCount: 5,
  zones: Uint32Array.of(0, 0, 1, 2, 0, NO_CLASS, 12, NO_CLASS, NO_CLASS, 4, 1, 1),
  bands: [
    {
      // Calibrated first band: 1, 1, 8, 0, 100, 3, 8, 0.5, -1, 1, missing, 1.
      values: Uint32Array.of(4, 4, 18, 2, 202, 8, 18, 3, 0, 4, 99, 4),
      scale: 0.5,
      offset: -1,
      noDataValue: 99
    },
    {
      values: Float32Array.of(-1, 1, 2, 0, 121, 0, 0, 0, 0, 0, 1, Infinity),
      validity: Uint32Array.of(1, 3, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1)
    }
  ]
};

const LARGE_SPECTRAL_VALUE = 2 ** 127;

export const DECIMAL_NODATA_SPECTRUM: SpectralClassificationFixture = {
  width: 1,
  height: 1,
  classCount: 1,
  zones: Uint32Array.of(0),
  bands: [{values: Float32Array.of(0.1), noDataValue: 0.1}]
};

export const OVERFLOW_COMPETITION_SPECTRA: SpectralClassificationFixture = {
  width: 3,
  height: 1,
  classCount: 2,
  zones: Uint32Array.of(0, 1, NO_CLASS),
  bands: [
    {values: Float32Array.of(LARGE_SPECTRAL_VALUE, LARGE_SPECTRAL_VALUE, -LARGE_SPECTRAL_VALUE)},
    {values: Float32Array.of(LARGE_SPECTRAL_VALUE, 0, -LARGE_SPECTRAL_VALUE)}
  ]
};

export const CANCELLATION_CASES = [
  {
    name: 'positive float32 residual',
    values: Float32Array.of(-2, 0.5 + 2 ** -24, 1.5, 1),
    mean: 2 ** -24 / 3,
    distance: [Math.PI, 0, 0, 0]
  },
  {
    name: 'positive binary64 residual',
    values: Float32Array.of(-1, 2 ** -60, 1, 1),
    mean: 2 ** -60 / 3,
    distance: [Math.PI, 0, 0, 0]
  },
  {
    name: 'negative binary64 residual',
    values: Float32Array.of(1, -(2 ** -60), -1, 1),
    mean: -(2 ** -60) / 3,
    distance: [Math.PI, 0, 0, Math.PI]
  }
].map(({name, values, mean, distance}) => ({
  name,
  scene: {
    width: 4,
    height: 1,
    classCount: 1,
    zones: Uint32Array.of(0, 0, 0, NO_CLASS),
    bands: [{values}]
  },
  // The opposite-sign terms cancel, leaving the indicated residual.
  // The binary64 oracle's ordinary sum also loses the last two residuals in input order.
  expected: {
    mean: [mean],
    classCounts: [3],
    labels: [0, 0, 0, 0],
    validity: [1, 1, 1, 1],
    distance,
    invalidCount: 0,
    unresolvedCount: 0
  }
}));

export const LARGE_SPECTRA: SpectralClassificationFixture = {
  width: 6,
  height: 1,
  classCount: 2,
  zones: Uint32Array.of(1, 1, NO_CLASS, NO_CLASS, NO_CLASS, NO_CLASS),
  bands: [
    {
      values: Float32Array.of(
        LARGE_SPECTRAL_VALUE,
        LARGE_SPECTRAL_VALUE,
        -LARGE_SPECTRAL_VALUE,
        0,
        -LARGE_SPECTRAL_VALUE,
        LARGE_SPECTRAL_VALUE / 2
      )
    },
    {values: Float32Array.of(0, 0, LARGE_SPECTRAL_VALUE, 0, 0, 0)}
  ]
};

const NEAR_PARALLEL_COMPONENT = 2 ** -17;

export const NEAR_PARALLEL_SPECTRA: SpectralClassificationFixture = {
  width: 4,
  height: 1,
  classCount: 2,
  zones: Uint32Array.of(0, 1, NO_CLASS, NO_CLASS),
  bands: [
    {values: Float32Array.of(1, 1, 16, 1)},
    {values: Float32Array.of(NEAR_PARALLEL_COMPONENT, 0, 0, -NEAR_PARALLEL_COMPONENT)}
  ]
};
