// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {computeRankMarkovOnCPU} from '../../../src/gpu-spatial-analysis/distribution-dynamics/cpu-rank-markov-operation';

export function makeInterpolatedRankPanel() {
  return {
    // The second row interpolates to 2. The fourth row lacks an endpoint; the fifth is masked.
    values: Float32Array.of(
      10,
      4,
      4,
      NaN,
      100,
      10,
      NaN,
      2,
      5,
      100,
      10,
      0,
      4,
      5,
      100,
      10,
      2,
      2,
      5,
      100
    ),
    mask: Uint32Array.of(1, 7, 1, 1, 0),
    options: {periodCount: 4, tieOrder: 'average', missingPanel: 'interpolate'} as const,
    stateCount: 9
  };
}

export function makeDirectedRankPanel(mode: 'full-rank' | 'geographic-rank') {
  return {
    values: Float32Array.of(7, 7, 1, 100, 1, 7, 7, 100),
    mask: Uint32Array.of(1, 1, 1, 0),
    options: {periodCount: 2, tieOrder: 'row-id', mode} as const,
    stateCount: 4
  };
}

/** Enumerate nonzero dense cells in row-major order, independently of GPU key encoding and RLE. */
export function getSparseRankMarkovOracle(
  panel: ReturnType<typeof makeInterpolatedRankPanel> | ReturnType<typeof makeDirectedRankPanel>,
  entryCapacity: number
) {
  const {values, options, stateCount, mask} = panel;
  const dense = computeRankMarkovOnCPU(values, options, mask);
  const rowOffsets = [0];
  const columnIndices: number[] = [];
  const counts: number[] = [];
  let requiredCount = 0;
  for (let sourceState = 0; sourceState < stateCount; sourceState++) {
    for (let destinationState = 0; destinationState < stateCount; destinationState++) {
      const count = dense.counts[sourceState * stateCount + destinationState];
      if (count === 0) continue;
      requiredCount++;
      if (counts.length < entryCapacity) {
        columnIndices.push(destinationState);
        counts.push(count);
      }
    }
    rowOffsets.push(counts.length);
  }
  return {
    dense,
    rowOffsets,
    columnIndices,
    counts,
    status: {count: counts.length, requiredCount, overflow: Number(requiredCount > entryCapacity)}
  };
}

/** Reconstruct the dense count words using only the visible slots of the CSR result. */
export function expandRankMarkovCounts(
  rowOffsets: readonly number[],
  columnIndices: readonly number[],
  counts: readonly number[]
): Uint32Array {
  const stateCount = rowOffsets.length - 1;
  const dense = new Uint32Array(stateCount * stateCount);
  for (let sourceState = 0; sourceState < stateCount; sourceState++) {
    for (let entry = rowOffsets[sourceState]; entry < rowOffsets[sourceState + 1]; entry++) {
      dense[sourceState * stateCount + columnIndices[entry]] = counts[entry];
    }
  }
  return dense;
}
