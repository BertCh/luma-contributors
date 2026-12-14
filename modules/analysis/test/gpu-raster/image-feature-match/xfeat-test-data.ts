// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {getPhilox4x32} from '../../../src/analysis-core/kernels/philox-random';
import type {ImageFeatureMatchOperationProps} from '../../../src/raster-analysis/image-feature-match/gpu-image-feature-match-operation';
import type {
  GPUImageFeatureMatchAffine,
  GPUImageFeatureMatchImage,
  GPUImageFeatureMatchKeypoints,
  GPUImageFeatureMatchOutput
} from '../../../src/raster-analysis/image-feature-match/gpu-image-feature-match';
import {XFEAT_AFFINE_RANSAC_PURPOSE} from '../../../src/raster-analysis/image-feature-match/image-feature-match-affine';
import {
  getXFeatWeightLayout,
  type XFeatChannels,
  type XFeatWeightLayout
} from '../../../src/raster-analysis/image-feature-match/image-feature-match-parameters';

export const REDUCED_CHANNELS: XFeatChannels = {
  stem: 2,
  downsample: 3,
  residual: 4,
  pyramid: 5,
  deep: 6,
  keypoint: 7
};

export const AFFINE_SEED_CASES = [
  {
    seed: 0x6fedc,
    draws: [3549471072, 1414363951, 3536880392, 2391929054],
    rows: [0, 2, 1],
    translation: [2, 3]
  },
  {
    seed: 0x5fedc,
    draws: [3087181701, 2380533544, 2100624499, 1389467723],
    rows: [3, 5, 4],
    translation: [-4, 5]
  }
] as const;

/** The shared CPU Philox oracle draws without replacement by removing rows from a pool. */
export function getAffineSample(seed: number, hypothesis: number, rowCount: number) {
  const draws = getPhilox4x32([hypothesis, 0, 0, 0], [seed, XFEAT_AFFINE_RANSAC_PURPOSE]);
  const remaining = Array.from({length: rowCount}, (_, row) => row);
  const rows = draws.slice(0, 3).map(word => remaining.splice(word % remaining.length, 1)[0]);
  return {draws, rows};
}

type OutputFactory = <Format extends 'float32' | 'uint32'>(
  name: string,
  format: Format,
  length: number
) => GraphDataView<Format>;

export function affineViews(view: OutputFactory): GPUImageFeatureMatchAffine {
  return {
    coefficients: view('affine', 'float32', 6),
    inlierCount: view('inlierCount', 'uint32', 1),
    validity: view('affineValidity', 'uint32', 1),
    status: {
      iterationCount: view('iterationCount', 'uint32', 1),
      converged: view('converged', 'uint32', 1),
      iterationLimitReached: view('iterationLimitReached', 'uint32', 1),
      approximation: view('approximation', 'uint32', 1)
    }
  };
}

export function outputViews(
  view: OutputFactory,
  keypointCount: number,
  matchCapacity: number,
  fitAffine = false
): GPUImageFeatureMatchOutput {
  const status = (name: string) => ({
    count: view(`${name}-count`, 'uint32', 1),
    requiredCount: view(`${name}-requiredCount`, 'uint32', 1),
    overflow: view(`${name}-overflow`, 'uint32', 1)
  });
  const features = (name: string): GPUImageFeatureMatchKeypoints => ({
    coordinates: view(`${name}-coordinates`, 'float32', keypointCount * 2),
    scores: view(`${name}-scores`, 'float32', keypointCount),
    descriptors: view(`${name}-descriptors`, 'float32', keypointCount * 64),
    validity: view(`${name}-validity`, 'uint32', keypointCount),
    status: {...status(name), invalidCount: view(`${name}-invalidCount`, 'uint32', 1)}
  });
  return {
    first: features('first'),
    second: features('second'),
    matches: {
      leftRows: view('leftRows', 'uint32', matchCapacity),
      rightRows: view('rightRows', 'uint32', matchCapacity),
      scores: view('matchScores', 'float32', matchCapacity),
      status: {...status('matches'), complete: view('complete', 'uint32', 1)}
    },
    ...(fitAffine ? {affine: affineViews(view)} : {})
  };
}

export function band(
  values: GraphDataView<'float32'>,
  validity?: GraphDataView<'uint32'>
): GPUImageFeatureMatchImage['bands'][0] {
  return {id: 'image', format: 'float32', storage: {kind: 'buffer', values}, validity};
}

function hashWord(word: number) {
  let mixed = Math.imul(word ^ (word >>> 16), 0x7feb352d);
  mixed = Math.imul(mixed ^ (mixed >>> 15), 0x846ca68b);
  return (mixed ^ (mixed >>> 16)) >>> 0;
}

export function randomWeights(layout: XFeatWeightLayout) {
  const shards = layout.shardLengths.map(length => new Float32Array(length));
  const offsets = layout.shardLengths.map((_, index) =>
    layout.shardLengths.slice(0, index).reduce((total, length) => total + length, 0)
  );
  for (const {shard, offset, shape} of Object.values(layout.layers)) {
    const [outputs, inputs, kernel] = shape;
    const fanIn = inputs * kernel ** 2;
    const kernelCount = outputs * fanIn;
    for (let index = 0; index < kernelCount + outputs; index++) {
      const random = (hashWord(offsets[shard] + offset + index) & 65535) / 32768 - 1;
      shards[shard][offset + index] = random * (index < kernelCount ? 1.6 / Math.sqrt(fanIn) : 0.2);
    }
  }
  return shards;
}

export function syntheticBand(width: number, height: number, channel: number, variant: number) {
  return Float32Array.from({length: width * height}, (_, index) => {
    const column = index % width;
    const row = Math.floor(index / width);
    return (
      ((13 * column +
        7 * row +
        (channel + 1) * row * column +
        7 * channel ** 2 +
        variant * (7 * column + 9 * row ** 2 + 21)) %
        257) /
      256
    );
  });
}

export function texturedBand(width: number, height: number, horizontal = 0, vertical = 0) {
  return Float32Array.from({length: width * height}, (_, index) => {
    const column = (index % width) - horizontal;
    const row = Math.floor(index / width) - vertical;
    if (column < 0 || column >= width || row < 0 || row >= height) return 0.5;
    const fine = hashWord(column * 719 + row * 93251) & 255;
    const coarse = hashWord(Math.floor(column / 5) * 631 + Math.floor(row / 5) * 56807 + 47) & 255;
    // The largest numerator is 4 * 255 + 127 = 1147.
    return (fine + 3 * coarse + ((7 * column + 13 * row) & 127)) / 1152;
  });
}

export function decodeFloat32(base64: string) {
  const bytes = Uint8Array.from(atob(base64), character => character.charCodeAt(0));
  const view = new DataView(bytes.buffer);
  return Float32Array.from({length: bytes.length / 4}, (_, index) =>
    view.getFloat32(index * 4, true)
  );
}

export function getXFeatOperationProps(maximumIterations?: number) {
  const layout = getXFeatWeightLayout(REDUCED_CHANNELS);
  const featureNames = (prefix: string) => ({
    coordinates: `${prefix}Coordinates`,
    scores: `${prefix}Scores`,
    descriptors: `${prefix}Descriptors`,
    validity: `${prefix}Validity`,
    status: {
      count: `${prefix}Count`,
      requiredCount: `${prefix}RequiredCount`,
      overflow: `${prefix}Overflow`
    }
  });
  const grid = {width: 32, height: 32};
  return {
    id: 'xfeat-operation',
    channels: REDUCED_CHANNELS,
    keypointCount: 12,
    matchCapacity: 12,
    maximumIterations,
    parameters: 'thresholds',
    weights: {layout, shards: layout.shardLengths.map((_, index) => `weights${index}`)},
    first: {grid, bands: [{values: 'leftImage'}]},
    second: {grid: {...grid}, bands: [{values: 'rightImage'}]},
    output: {
      first: featureNames('first'),
      second: featureNames('second'),
      matches: {
        leftRows: 'leftRows',
        rightRows: 'rightRows',
        scores: 'cosine',
        status: {
          count: 'matchCount',
          requiredCount: 'requiredMatches',
          overflow: 'overflow',
          complete: 'complete'
        }
      },
      affine:
        maximumIterations === undefined
          ? undefined
          : {
              coefficients: 'affineCoefficients',
              inlierCount: 'inlierCount',
              validity: 'affineValidity',
              status: {
                iterationCount: 'iterationCount',
                converged: 'converged',
                iterationLimitReached: 'iterationLimitReached',
                approximation: 'approximation'
              }
            }
    }
  } satisfies ImageFeatureMatchOperationProps;
}
