// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getPhilox4x32, PHILOX_PURPOSES} from '../../../src/analysis-core/kernels/philox-random';

type Triple = readonly [number, number, number];

export type ReferenceVolume = {
  dimensions: Triple;
  values: Float32Array;
  validity?: Uint32Array;
};

export type ReferenceGaussian = {
  centre: Triple;
  sigma: Triple;
  amplitude: number;
};

type FitSettings = {
  seed: number;
  initialSigma: number;
  learningRate: number;
  splatCount: number;
  batchSize: number;
  maximumIterations: number;
};

export function getReferenceVoxelCentre(voxel: number, dimensions: Triple): Triple {
  const [columns, rows] = dimensions;
  const z = Math.floor(voxel / (columns * rows));
  const withinLayer = voxel - z * columns * rows;
  const y = Math.floor(withinLayer / columns);
  return [withinLayer - y * columns + 0.5, y + 0.5, z + 0.5];
}

export function evaluateGaussianSum(
  point: Triple,
  gaussians: readonly ReferenceGaussian[]
): number {
  return gaussians.reduce((prediction, {centre, sigma, amplitude}) => {
    const scale = point.reduce(
      (product, coordinate, axis) =>
        product * Math.exp(-0.5 * ((coordinate - centre[axis]) / sigma[axis]) ** 2),
      1
    );
    return prediction + amplitude * scale;
  }, 0);
}

function isEligible(volume: ReferenceVolume, voxel: number): boolean {
  const value = volume.values[voxel];
  return (
    (volume.validity === undefined || volume.validity[voxel] !== 0) &&
    (value === 0 || (value >= 2 ** -126 && value <= Math.fround(1e30)))
  );
}

/** Report independently from published scene coordinates with a direct float64 sum of squares. */
export function measureReferenceVolume(
  volume: ReferenceVolume,
  gaussians: readonly ReferenceGaussian[],
  origin: Triple = [0, 0, 0],
  cellSize = 1
) {
  const [columns, rows, layers] = volume.dimensions;
  let peak = 0;
  for (let voxel = 0; voxel < volume.values.length; voxel++) {
    if (isEligible(volume, voxel)) peak = Math.max(peak, volume.values[voxel]);
  }
  const tiles: {
    maximumAbsoluteError: number;
    rootMeanSquaredError: number;
    peakSignalToNoiseRatio: number;
    validCount: number;
  }[] = [];
  for (let firstLayer = 0; firstLayer < layers; firstLayer += 4) {
    for (let firstRow = 0; firstRow < rows; firstRow += 4) {
      for (let firstColumn = 0; firstColumn < columns; firstColumn += 4) {
        const errors: number[] = [];
        for (let z = firstLayer; z < Math.min(firstLayer + 4, layers); z++) {
          for (let y = firstRow; y < Math.min(firstRow + 4, rows); y++) {
            for (let x = firstColumn; x < Math.min(firstColumn + 4, columns); x++) {
              const voxel = (z * rows + y) * columns + x;
              if (!isEligible(volume, voxel)) continue;
              const point: Triple = [
                origin[0] + cellSize * (x + 0.5),
                origin[1] + cellSize * (y + 0.5),
                origin[2] + cellSize * (z + 0.5)
              ];
              errors.push(Math.abs(evaluateGaussianSum(point, gaussians) - volume.values[voxel]));
            }
          }
        }
        const validCount = errors.length;
        const rootMeanSquaredError = Math.sqrt(
          errors.reduce((sum, value) => sum + value ** 2, 0) / validCount
        );
        tiles.push({
          maximumAbsoluteError: validCount ? Math.max(...errors) : NaN,
          rootMeanSquaredError,
          peakSignalToNoiseRatio:
            rootMeanSquaredError === 0 ? Infinity : 20 * Math.log10(peak / rootMeanSquaredError),
          validCount
        });
      }
    }
  }
  return {peak, tiles};
}

const UINT32_RANGE = 1n << 32n;

function* getReferenceWords(seed: number, row: number, iteration: number, phase: number) {
  for (let block = 0; ; block++) {
    yield* getPhilox4x32(
      [block, row, 8 * iteration + phase, PHILOX_PURPOSES.fittingMinibatchOrder.id],
      [seed, 0]
    );
  }
}

function getBoundedReferenceWord(nextWord: () => bigint, count: bigint): bigint {
  const threshold = UINT32_RANGE % count;
  let product = nextWord() * count;
  while (product % UINT32_RANGE < threshold) product = nextWord() * count;
  return product / UINT32_RANGE;
}

export function drawReferenceRank(
  seed: number,
  row: number,
  iteration: number,
  phase: number,
  count: bigint
): bigint {
  const words = getReferenceWords(seed, row, iteration, phase);
  const nextWord = () => BigInt(words.next().value as number);
  if (count < UINT32_RANGE) return getBoundedReferenceWord(nextWord, count);
  const highWordCount = (count - 1n) / UINT32_RANGE + 1n;
  let rank: bigint;
  do {
    rank = getBoundedReferenceWord(nextWord, highWordCount) * UINT32_RANGE + nextWord();
  } while (rank >= count);
  return rank;
}

function decodeGaussians(weights: readonly number[], peak: number): ReferenceGaussian[] {
  return Array.from({length: weights.length / 7}, (_, splat) => {
    const base = 7 * splat;
    return {
      centre: [weights[base], weights[base + 1], weights[base + 2]],
      sigma: [
        Math.exp(weights[base + 3]),
        Math.exp(weights[base + 4]),
        Math.exp(weights[base + 5])
      ],
      amplitude: peak * weights[base + 6]
    };
  });
}

/** Float64 finite-difference objective and Adam. Only the Philox random words are shared. */
export function fitReferenceVolume(
  volume: ReferenceVolume,
  options: FitSettings
): ReferenceGaussian[] {
  const usableVoxels = Array.from(volume.values.keys()).filter(voxel => isEligible(volume, voxel));
  if (!usableVoxels.length) return [];
  const peak = Math.max(...usableVoxels.map(voxel => volume.values[voxel]));
  // Use float64 density ratios and a linear walk over the independent masses.
  const masses = usableVoxels.map(voxel =>
    peak > 0 ? BigInt(Math.round((volume.values[voxel] / peak) * 2 ** 40)) : 1n
  );
  const totalMass = masses.reduce((total, mass) => total + mass, 0n);
  const initialLogSigma = Math.log(options.initialSigma);
  const weights = Array.from({length: options.splatCount}, (_, splat) => {
    let rank = drawReferenceRank(options.seed, splat, 0, 3, totalMass);
    let selected = 0;
    while (rank >= masses[selected]) rank -= masses[selected++];
    const voxel = usableVoxels[selected];
    return [
      ...getReferenceVoxelCentre(voxel, volume.dimensions),
      initialLogSigma,
      initialLogSigma,
      initialLogSigma,
      peak > 0 ? volume.values[voxel] / peak / options.splatCount : 0
    ];
  }).flat();
  if (peak === 0) return decodeGaussians(weights, 0);

  const firstMoments = new Float64Array(weights.length);
  const secondMoments = new Float64Array(weights.length);
  const firstDecay = Math.fround(0.9);
  const secondDecay = Math.fround(0.999);
  const epsilon = Math.fround(1e-8);
  for (let iteration = 0; iteration < options.maximumIterations; iteration++) {
    const batch =
      usableVoxels.length <= options.batchSize
        ? usableVoxels
        : Array.from(
            {length: options.batchSize},
            (_, row) =>
              usableVoxels[
                Number(
                  drawReferenceRank(options.seed, row, iteration, 4, BigInt(usableVoxels.length))
                )
              ]
          );
    const evaluateLoss = () => {
      const gaussians = decodeGaussians(weights, 1);
      return (
        batch.reduce((sum, voxel) => {
          const prediction = evaluateGaussianSum(
            getReferenceVoxelCentre(voxel, volume.dimensions),
            gaussians
          );
          return sum + (prediction - volume.values[voxel] / peak) ** 2;
        }, 0) / batch.length
      );
    };
    const difference = 1e-5;
    const gradients = weights.map((value, parameter) => {
      weights[parameter] = value - difference;
      const lossBelow = evaluateLoss();
      weights[parameter] = value + difference;
      const lossAbove = evaluateLoss();
      weights[parameter] = value;
      return (lossAbove - lossBelow) / (2 * difference);
    });
    for (const [parameter, gradient] of gradients.entries()) {
      firstMoments[parameter] = firstDecay * firstMoments[parameter] + (1 - firstDecay) * gradient;
      secondMoments[parameter] =
        secondDecay * secondMoments[parameter] + (1 - secondDecay) * gradient ** 2;
      const first = firstMoments[parameter] / (1 - firstDecay ** (iteration + 1));
      const second = secondMoments[parameter] / (1 - secondDecay ** (iteration + 1));
      const next =
        weights[parameter] - (options.learningRate * first) / (Math.sqrt(second) + epsilon);
      const component = parameter % 7;
      const lower = component < 3 ? 0.5 : component < 6 ? Math.log(0.25) : 0;
      const upper =
        component < 3 ? volume.dimensions[component] - 0.5 : component < 6 ? Math.log(8192) : 1;
      weights[parameter] = Math.max(lower, Math.min(upper, next));
    }
  }
  return decodeGaussians(weights, peak);
}
