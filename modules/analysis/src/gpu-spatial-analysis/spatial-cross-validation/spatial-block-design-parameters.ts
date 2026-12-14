// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {
  validateCapacity,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';

/** Ward searches every pair of live clusters at each merge. */
const MAXIMUM_HIERARCHICAL_ROW_COUNT = 64;
/** The serial block census and response ranking are quadratic in this count. */
const MAXIMUM_BALANCED_BLOCK_ROW_COUNT = 256;
/** Bounds the per-fold histogram and the overcluster merge tables. */
const MAXIMUM_BLOCK_DESIGN_FOLD_COUNT = 16;
/** Bounds the per-fold and per-block histograms. */
const MAXIMUM_RESPONSE_STRATUM_COUNT = 16;
const DEFAULT_HIERARCHICAL_CANDIDATE_COUNT = 8;

export type SpatialValidationResponseStrata =
  | {responseKind: 'classes'; classCount: number}
  | {responseKind: 'quantiles'; quantileCount: number};

/**
 * Response-balanced folds over indivisible supplied blocks. Rows with absent responses are
 * excluded. Quantile bins use the nearest-rank empirical quantile and keep equal values together.
 */
export type GPUSpatialValidationBalancedBlocksDesign = {
  mode: 'balanced-blocks';
  /** Four floats [status, usable block count, squared imbalance, NaN]. */
  diagnostics?: GraphDataView<'float32'>;
} & (
  | {responseKind: 'classes'; classCount: number; response: GraphDataView<'uint32'>}
  | {responseKind: 'quantiles'; quantileCount: number; response: GraphDataView<'float32'>}
);

export function validateBalancedBlockDesign(
  id: string,
  design: SpatialValidationResponseStrata,
  rowCount: number,
  foldCount: number
): void {
  validateCapacity(id, 'design rows', rowCount, 2, MAXIMUM_BALANCED_BLOCK_ROW_COUNT);
  validateCapacity(id, 'foldCount', foldCount, 2, MAXIMUM_BLOCK_DESIGN_FOLD_COUNT);
  validateBalancedBlockResponseStrata(id, design, MAXIMUM_RESPONSE_STRATUM_COUNT);
}

export function validateBalancedBlockResponseStrata(
  id: string,
  design: SpatialValidationResponseStrata,
  maximumStratumCount = 0xffffffff
): void {
  validateRequirement(
    id,
    design.responseKind === 'classes' || design.responseKind === 'quantiles',
    'design.responseKind must be classes or quantiles'
  );
  if (design.responseKind === 'classes') {
    validateCapacity(id, 'design.classCount', design.classCount, 1, maximumStratumCount);
  } else {
    validateCapacity(id, 'design.quantileCount', design.quantileCount, 2, maximumStratumCount);
  }
}

export function validateKNNDMBlockCandidateMethod(
  id: string,
  candidateMethod: 'lloyd' | 'hierarchical' | undefined,
  hasCandidates: boolean
): void {
  validateRequirement(
    id,
    candidateMethod === undefined ||
      candidateMethod === 'lloyd' ||
      candidateMethod === 'hierarchical',
    'design.candidateMethod must be lloyd or hierarchical'
  );
  validateRequirement(
    id,
    candidateMethod !== 'hierarchical' || !hasCandidates,
    'design.candidates must be omitted with design.candidateMethod hierarchical'
  );
}

export function getHierarchicalCandidateCount(
  rowCount: number,
  foldCount: number,
  candidateCount?: number
): number {
  return (
    candidateCount ??
    Math.min(
      DEFAULT_HIERARCHICAL_CANDIDATE_COUNT,
      getMaximumHierarchicalCandidateCount(rowCount, foldCount)
    )
  );
}

export function getMaximumHierarchicalCandidateCount(rowCount: number, foldCount: number): number {
  return Math.max(foldCount, rowCount - 2) - foldCount + 1;
}

/** Sample consecutive integer cuts only when the budget spans the full grid. */
export function getHierarchicalCutSizes(
  rowCount: number,
  foldCount: number,
  candidateCount: number
): number[] {
  const cuts = [foldCount];
  if (candidateCount === 1) return cuts;
  const maximumCut = Math.max(foldCount, rowCount - 2);
  const logSpan = Math.log(maximumCut / foldCount);
  for (let candidate = 1; candidate < candidateCount - 1; candidate++) {
    const proposedCut = Math.round(
      foldCount * Math.exp((logSpan * candidate) / (candidateCount - 1))
    );
    const latestCut = maximumCut - (candidateCount - 1 - candidate);
    cuts.push(Math.min(latestCut, Math.max(cuts[candidate - 1] + 1, proposedCut)));
  }
  cuts.push(maximumCut);
  return cuts;
}

export function validateHierarchicalMaximumFoldFraction(
  id: string,
  foldCount: number,
  maximumFoldFraction: number = 0.8
): void {
  validateRequirement(
    id,
    maximumFoldFraction > 1 / foldCount && maximumFoldFraction < 1,
    'design.maximumFoldFraction must be in (1 / foldCount, 1)'
  );
}

export function getHierarchicalMaximumFoldSize(
  rowCount: number,
  maximumFoldFraction: number = 0.8
): number {
  return Math.floor(rowCount * maximumFoldFraction);
}

export function validateHierarchicalBlockDesign(
  id: string,
  rowCount: number,
  foldCount: number,
  candidateCount?: number
): void {
  validateCapacity(id, 'design rows', rowCount, 2, MAXIMUM_HIERARCHICAL_ROW_COUNT);
  validateCapacity(
    id,
    'foldCount',
    foldCount,
    2,
    Math.min(rowCount, MAXIMUM_BLOCK_DESIGN_FOLD_COUNT)
  );
  validateCapacity(
    id,
    'design.candidateCount',
    getHierarchicalCandidateCount(rowCount, foldCount, candidateCount),
    1,
    getMaximumHierarchicalCandidateCount(rowCount, foldCount)
  );
}
