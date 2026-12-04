// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';

export const GRID: GPURasterMetadata = {
  width: 3,
  height: 2,
  affine: [0, 2, 10, -3, 1, 20],
  pixelInterpretation: 'area'
};

export const NARROW_GRID: GPURasterMetadata = {
  width: 3,
  height: 2,
  affine: [0.25, 0, 5_000_000, 0, 1, 0],
  pixelInterpretation: 'area'
};

export const VECTORS = [1, 0, 0, 1, 1, 1, 1, 1, -1, 0, 1, 0];
export const MASK = [1, 1, 1, 1, 1, 0];
export const CLASSES = ['Forest', 'Water', 'Built'] as const;
export const MISSING = 0xffffffff;

export const PIXEL_CENTERS = [
  [11, 19],
  [11, 16],
  [11, 13],
  [13, 20],
  [13, 17],
  [13, 14]
] as const;

type Stage = 'add' | 'relabel' | 'erase-first' | 'masked-relabel' | 'erase-last';

/** Closed-form expectations for the fixed fixture, including native row and rank order. */
export function expectedCorrectionFrame(stage: Stage) {
  const ordinaryValidity = [1, 1, 1, 1, 1, 0];
  const noPackLoss = {invalidCount: 0, candidateOverflow: 0, complete: 0};
  if (stage === 'erase-last') {
    return {
      labels: Array<number>(6).fill(MISSING),
      probabilities: Array<number>(18).fill(NaN),
      margin: Array<number>(6).fill(NaN),
      validity: Array<number>(6).fill(0),
      classCounts: [0, 0, 0],
      suggestions: {ids: [MISSING, MISSING], count: 0, requiredCount: 0, overflow: 0},
      status: {...noPackLoss, complete: 1}
    };
  }

  if (stage === 'add') {
    // Cosines against the first two vectors are (1, 0), (0, 1), two ties, and (-1, 0).
    // At T = 1 the non-tied winner has odds e:1, irrespective of the two score offsets.
    const lower = 1 / (1 + Math.E);
    const higher = 1 - lower;
    const gap = higher - lower;
    return {
      labels: [0, 1, 0, 0, 1, MISSING],
      probabilities: [
        higher,
        lower,
        0,
        lower,
        higher,
        0,
        0.5,
        0.5,
        0,
        0.5,
        0.5,
        0,
        lower,
        higher,
        0,
        NaN,
        NaN,
        NaN
      ],
      margin: [gap, gap, 0, 0, gap, NaN],
      validity: ordinaryValidity,
      classCounts: [1, 1, 0],
      suggestions: {ids: [2, 3], count: 2, requiredCount: 3, overflow: 1},
      status: noPackLoss
    };
  }

  // Relabelling leaves only Water. Erasing slot zero makes pixel zero eligible at margin one.
  // The masked replacement must preserve the remaining label on pixel one.
  const relabel = stage === 'relabel';
  return {
    labels: [1, 1, 1, 1, 1, MISSING],
    probabilities: [...Array.from({length: 5}, () => [0, 1, 0]).flat(), NaN, NaN, NaN],
    margin: [1, 1, 1, 1, 1, NaN],
    validity: ordinaryValidity,
    classCounts: [0, relabel ? 2 : 1, 0],
    suggestions: {
      ids: relabel ? [2, 3] : [0, 2],
      count: 2,
      requiredCount: relabel ? 3 : 4,
      overflow: 1
    },
    status: {...noPackLoss, invalidCount: Number(stage === 'masked-relabel')}
  };
}
