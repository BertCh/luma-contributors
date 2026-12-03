// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUAnalysisRoute} from '../ontology/spatial-analysis-ontology';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import type {GPURankMarkovProps} from './gpu-rank-markov';

/** Pairwise ranking compares every pair and is retained as the small reference route. */
export const GPU_RANK_MARKOV_PAIRWISE_MAXIMUM_ROWS = 64;

/** Average ranks live on the half-rank lattice; state IDs are twice the rank. @internal */
export function getRankMarkovStateCount(
  rowCount: number,
  tieOrder: GPURankMarkovProps['tieOrder']
): number {
  return tieOrder === 'average' ? 2 * rowCount - 1 : rowCount;
}

/** Validates the shared statistical policies before a route interprets them. @internal */
export function validateRankMarkovOptions(
  id: string,
  options: Pick<GPURankMarkovProps, 'mode' | 'tieOrder' | 'missingPanel'>
): void {
  const {mode, tieOrder, missingPanel} = options;
  validateRequirement(
    id,
    mode === undefined || mode === 'full-rank' || mode === 'geographic-rank',
    `mode must be full-rank or geographic-rank; received ${String(mode)}`
  );
  validateRequirement(
    id,
    tieOrder === undefined ||
      tieOrder === 'giddy' ||
      tieOrder === 'row-id' ||
      tieOrder === 'average',
    `tieOrder must be giddy, row-id or average; received ${String(tieOrder)}`
  );
  validateRequirement(
    id,
    tieOrder !== 'average' || mode !== 'geographic-rank',
    "tieOrder: 'average' requires mode: 'full-rank' because geographic-rank needs one occupant per rank"
  );
  validateRequirement(
    id,
    missingPanel === undefined ||
      missingPanel === 'complete-case' ||
      missingPanel === 'interpolate',
    `missingPanel must be complete-case or interpolate; received ${String(missingPanel)}`
  );
}

export const GPU_RANK_MARKOV_ROUTES: readonly GPUAnalysisRoute[] = [
  {
    name: 'auto-pairwise-crossover',
    kind: 'auto-crossover',
    quantity: 'rowCount',
    unit: 'rows',
    appliesWhen: 'rankingMethod auto',
    maximum: GPU_RANK_MARKOV_PAIRWISE_MAXIMUM_ROWS,
    scope: 'domain',
    alternative: "rankingMethod: 'sorted' subject to dense bindings and the command-node budget",
    accuracyImplications:
      'Both routes use the same rank encoding and exact integer transition counts for the selected policies.',
    source: 'modules/analysis/src/gpu-spatial-analysis/distribution-dynamics/gpu-rank-markov.ts',
    planner: {
      package: '@luma-contributors/analysis/gpu-spatial-analysis',
      exportName: 'GPURankMarkov'
    }
  }
];
