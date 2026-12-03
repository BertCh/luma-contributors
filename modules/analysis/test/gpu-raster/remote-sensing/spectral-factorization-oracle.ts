// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getPhilox4x32,
  getPhiloxUnitFloat,
  PHILOX_PURPOSES
} from '../../../src/analysis-core/kernels/philox-random';

export const DISCOVERY_SPECTRA = [
  [10, -5, 8],
  [14, -5, 8],
  [10, -2, 12],
  [11, -4, 9],
  [100, 200, 300],
  [0, Number.NaN, 0]
];
export const DISCOVERY_MASK = [
  [1, 1, 1],
  [1, 1, 1],
  [1, 1, 1],
  [1, 1, 1],
  [1, 0, 1],
  [1, 1, 1]
];

export const NMF_SPECTRA = [
  [3, 1, 0],
  [1, 2, 4],
  [0, 1, 3],
  [8, 9, 10],
  [1, -2, 3]
];
export const NMF_MASK = [
  [1, 1, 1],
  [1, 1, 1],
  [1, 1, 1],
  [1, 0, 1],
  [1, 1, 1]
];

function spectralWord(seed: number, phase: number, address: number): number {
  return getPhilox4x32(
    [address, 0, phase, PHILOX_PURPOSES.fittingMinibatchOrder.id],
    [seed, 0x52533130]
  )[0];
}

/** Pick a fixture seed whose anchor is the interior pixel, so discovery must exchange it. */
export function getInteriorAnchorSeed(): number {
  for (let seed = 0; seed < 128; seed++) {
    const interiorKey = spectralWord(seed, 705, 3);
    if ([0, 1, 2].every(row => interiorKey < spectralWord(seed, 705, row))) return seed;
  }
  throw new Error('interior anchor fixture needs a seed');
}

/** Exhaustive 3D triangle oracle using a cross product, independently of Gram and Cholesky. */
export function findMaximumTriangle(
  spectra: readonly number[][],
  mask: readonly number[][]
): {rows: number[]; squaredDoubleArea: number} {
  let result = {rows: [] as number[], squaredDoubleArea: 0};
  const eligible = spectra.map((spectrum, index) =>
    spectrum.every((value, band) => Number.isFinite(value) && mask[index][band] !== 0)
  );
  for (let first = 0; first < spectra.length; first++) {
    if (!eligible[first]) continue;
    for (let second = first + 1; second < spectra.length; second++) {
      if (!eligible[second]) continue;
      for (let third = second + 1; third < spectra.length; third++) {
        if (!eligible[third]) continue;
        const firstEdge = spectra[second].map((value, band) => value - spectra[first][band]);
        const secondEdge = spectra[third].map((value, band) => value - spectra[first][band]);
        const squaredDoubleArea = firstEdge.reduce((sum, _, axis) => {
          const next = (axis + 1) % 3;
          const last = (axis + 2) % 3;
          return (
            sum + (firstEdge[next] * secondEdge[last] - firstEdge[last] * secondEdge[next]) ** 2
          );
        }, 0);
        if (squaredDoubleArea > result.squaredDoubleArea) {
          result = {rows: [first, second, third], squaredDoubleArea};
        }
      }
    }
  }
  return result;
}

function dot(first: readonly number[], second: readonly number[]): number {
  return first.reduce((sum, value, index) => sum + value * second[index], 0);
}

function reconstruct(spectrumWeights: number[], signatures: readonly number[][]): number[] {
  return signatures[0].map((_, band) =>
    spectrumWeights.reduce((sum, weight, member) => sum + weight * signatures[member][band], 0)
  );
}

export function squaredDifference(first: readonly number[], second: readonly number[]): number {
  return first.reduce((sum, value, index) => sum + (value - second[index]) ** 2, 0);
}

/** ISRA evaluates E'X and E'(Ea) directly, without forming a normal matrix. */
export function computeISRAIteration(
  spectrum: number[],
  signatures: number[][],
  abundance: number[],
  mask: number[]
): number[] {
  const predicted = reconstruct(abundance, signatures);
  const usable = spectrum.map(
    (value, band) =>
      mask[band] !== 0 &&
      Number.isFinite(value) &&
      signatures.every(signature => Number.isFinite(signature[band]))
  );
  return signatures.map((signature, member) => {
    const numerator = signature.reduce(
      (sum, value, band) => (usable[band] ? sum + value * spectrum[band] : sum),
      0
    );
    const denominator = signature.reduce(
      (sum, value, band) => (usable[band] ? sum + value * predicted[band] : sum),
      0
    );
    return denominator > 0 ? (abundance[member] * numerator) / denominator : 0;
  });
}

/** One alternating NMF sweep via explicit reconstruction, in original spectral units. */
export function computeNMFSweep(
  spectra: number[][],
  mask: number[][],
  memberCount: number,
  seed: number,
  sweep: boolean
): {abundances: number[][]; endmembers: number[][]; residual: number; validity: number[]} {
  const validity = spectra.map((spectrum, row) =>
    Number(
      spectrum.every((value, band) => mask[row][band] !== 0 && Number.isFinite(value) && value >= 0)
    )
  );
  const validSpectra = spectra.filter((_, row) => validity[row] !== 0);
  const bandCount = spectra[0].length;
  const enoughRows = validSpectra.length >= memberCount;
  const scale = Math.max(0, ...validSpectra.flat());
  if (!enoughRows || scale === 0) {
    const factor = enoughRows ? 0 : Number.NaN;
    return {
      abundances: validity.map(usable =>
        Array<number>(memberCount).fill(usable ? factor : Number.NaN)
      ),
      endmembers: Array.from({length: memberCount}, () => Array<number>(bandCount).fill(factor)),
      residual: factor,
      validity: enoughRows ? validity : validity.map(() => 0)
    };
  }
  const randomPositive = (phase: number, entry: number) =>
    0.25 + 0.75 * getPhiloxUnitFloat(spectralWord(seed, phase, entry));
  let abundances = spectra.map((_, row) =>
    Array.from({length: memberCount}, (_, member) =>
      validity[row] ? randomPositive(706, row * memberCount + member) / memberCount : Number.NaN
    )
  );
  let endmembers = Array.from({length: memberCount}, (_, member) =>
    Array.from(
      {length: bandCount},
      (_, band) => scale * randomPositive(707, member * bandCount + band)
    )
  );

  if (sweep) {
    const firstPrediction = abundances.map(weights => reconstruct(weights, endmembers));
    abundances = abundances.map((weights, row) =>
      weights.map((weight, member) => {
        if (!validity[row]) return Number.NaN;
        const denominator = dot(firstPrediction[row], endmembers[member]);
        return denominator > 0 ? (weight * dot(spectra[row], endmembers[member])) / denominator : 0;
      })
    );
    const secondPrediction = abundances.map(weights => reconstruct(weights, endmembers));
    endmembers = endmembers.map((signature, member) =>
      signature.map((value, band) => {
        let numerator = 0;
        let denominator = 0;
        for (const [row, spectrum] of spectra.entries()) {
          if (!validity[row]) continue;
          numerator += spectrum[band] * abundances[row][member];
          denominator += secondPrediction[row][band] * abundances[row][member];
        }
        return denominator > 0 ? (value * numerator) / denominator : 0;
      })
    );
  }

  const residual = spectra.reduce(
    (sum, spectrum, row) =>
      validity[row]
        ? sum + squaredDifference(spectrum, reconstruct(abundances[row], endmembers))
        : sum,
    0
  );
  return {abundances, endmembers, residual, validity};
}
