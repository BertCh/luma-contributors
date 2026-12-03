// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateCapacity,
  validateRequirement
} from '../../../analysis-core/kernels/gpu-contributor-utils';

/** Dedicated Philox counter range, disjoint from hierarchy addresses and systematic draws. */
export const SURVEY_ROLE_PHASE_COUNTER_BASE = 0x40000000;

/** One count per allocation and a combined request that fits the frame. */
export function validateSurveyReplacementCounts(
  id: string,
  counts: readonly number[],
  allocations: readonly {sampleCount: number}[],
  rowCount: number,
  maximumCombinedCount = rowCount
): number {
  validateRequirement(
    id,
    Array.isArray(counts),
    'replacement.oversampleCounts must be an array with one entry per allocation'
  );
  validateRequirement(
    id,
    counts.length === allocations.length,
    'replacement.oversampleCounts must have one entry per allocation'
  );
  let oversampleCount = 0;
  let combinedCount = 0;
  for (const [allocationIndex, count] of counts.entries()) {
    const {sampleCount} = allocations[allocationIndex];
    validateCapacity(
      id,
      `replacement.oversampleCounts[${allocationIndex}]`,
      count,
      0,
      rowCount - sampleCount
    );
    oversampleCount += count;
    combinedCount += sampleCount + count;
  }
  validateCapacity(
    id,
    'replacement.oversampleCounts plus allocations sampleCount',
    combinedCount,
    1,
    Math.min(rowCount, maximumCombinedCount)
  );
  return oversampleCount;
}

/** First visits under padded digit reversal, applied to the uniformly rotated hierarchy. */
export function getSurveyReversePoolOrder(drawCount: number, rolePhase: number): number[] {
  let paddedCount = 1;
  while (paddedCount < drawCount) paddedCount *= 4;
  const visited = new Set<number>();
  const order: number[] = [];
  for (let ordinal = 0; ordinal < paddedCount; ordinal++) {
    let digits = ordinal;
    let reversed = 0;
    for (let place = 1; place < paddedCount; place *= 4) {
      reversed = reversed * 4 + (digits % 4);
      digits = Math.floor(digits / 4);
    }
    const rank = Math.floor((reversed * drawCount) / paddedCount);
    if (!visited.has(rank)) {
      visited.add(rank);
      order.push((rank + rolePhase) % drawCount);
    }
  }
  return order;
}
