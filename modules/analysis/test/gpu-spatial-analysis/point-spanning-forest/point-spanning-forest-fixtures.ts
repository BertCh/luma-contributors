// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPUPointMinimumSpanningForestOutput} from '../../../src/gpu-spatial-analysis/point-spanning-forest/index';
import type {Point, WeightedEdge} from './point-spanning-forest-oracle';

type ForestFormat = 'uint32' | 'uint32x2' | 'float32' | 'float32x2';

export function createForestOutput(
  view: <Format extends ForestFormat>(format: Format, length: number) => GraphDataView<Format>,
  vertexCount: number,
  capacity: number,
  verify: boolean
): GPUPointMinimumSpanningForestOutput {
  const scalar = () => view('uint32', 1);
  return {
    ids: view('uint32', capacity),
    endpoints: view('uint32x2', capacity),
    weights: view('float32', capacity),
    persistencePairs: view('float32x2', capacity),
    clusterLabels: view('uint32', vertexCount),
    status: {
      count: scalar(),
      requiredCount: scalar(),
      overflow: scalar(),
      candidateOverflow: scalar(),
      componentCount: scalar(),
      invalidCount: scalar(),
      iterationCount: scalar(),
      converged: scalar(),
      iterationLimitReached: scalar(),
      approximation: scalar(),
      complete: scalar(),
      ...(verify
        ? {cutPropertyVerified: scalar(), euclideanMinimumSpanningTreeVerified: scalar()}
        : {})
    }
  };
}

export const COLLINEAR_POINTS: readonly Point[] = [
  [0, 0],
  [1, 0],
  [2, 0],
  [3, 0]
];
export const DUPLICATES_AND_CLUSTERS: readonly Point[] = [
  [0, 0],
  [0, 0],
  [1, 0],
  [5, 0],
  [6, 0]
];
export const TWO_ROUND_POINTS: readonly Point[] = [
  [0, 0],
  [1, 0],
  [4, 0],
  [5, 0]
];
export const MISSING_CHEAPER_CHORD: readonly Point[] = [
  [2, 7],
  [10, 9],
  [13, 12],
  [11, 1],
  [0, 8],
  [1, 5]
];

/** Two pairs merge before the weight-2 bridge. The parallel edge ties by source slot. */
export const UNSORTED_EDGES: readonly WeightedEdge[] = [
  [3, 2, 1],
  [3, 0, 9],
  [2, 1, 2],
  [1, 0, -0],
  [0, 1, 0],
  [2, 2, 0],
  [0, 2, 3]
];

/** The AB chord is strictly longer than AC, but both lengths round to 4096 in f32. */
export const ROUNDED_TRIANGLE: readonly Point[] = [
  [0, 0],
  [4096, 1],
  [4096, 0]
];
export const ROUNDED_NEIGHBOR_BOUNDARY: readonly Point[] = [
  [0, 0],
  [8195, 3],
  [8195, 2]
];
export const ROUNDED_LENGTH_CUTOFF = 8195;
export const ROUNDED_LENGTH = 8195.0009765625;
export const TINY_SPACING = 2 ** -80;
