// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPU_CAPACITATED_P_MEDIAN_LIMITS} from '../../../analysis-core/contracts/capacitated-p-median-limits';

export {GPU_CAPACITATED_P_MEDIAN_LIMITS} from '../../../analysis-core/contracts/capacitated-p-median-limits';

export const DEFAULT_MAXIMUM_ITERATIONS = 12;
export const DEFAULT_MAXIMUM_TRANSPORT_ITERATIONS = 64;
/** Unreachable input cost and unavailable scalar result. */
export const GPU_CAPACITATED_P_MEDIAN_MISSING = 0xffffffff;

const STATE_FIELDS = [
  'VALID',
  'INPUT_INCOMPLETE',
  'CONVERGED',
  'ITERATION_COUNT',
  'TOTAL_DEMAND',
  'INITIAL_STEP',
  'CURRENT_MASK',
  'BEST_MASK',
  'BEST_LOWER_BOUND',
  'BEST_OBJECTIVE',
  'UNSPLIT_OBJECTIVE',
  'UNSPLIT_MASK'
] as const;

export const CAPACITATED_P_MEDIAN_STATE_WORD_COUNT = STATE_FIELDS.length;

// Multipliers may exceed the highest unit cost so even the most expensive arc can be activated.
const MAXIMUM_PRICE = 2 * GPU_CAPACITATED_P_MEDIAN_LIMITS.maximumUnitCost + 1;
const MAXIMUM_STEP = 8192;

export function getCapacitatedPMedianDeclarations(
  demandCount: number,
  facilityCount: number,
  selectCount: number
): string {
  const entries = [
    ...STATE_FIELDS.map((field, index) => [field, index] as const),
    ['STATE_WORD_COUNT', CAPACITATED_P_MEDIAN_STATE_WORD_COUNT],
    ['DEMAND_COUNT', demandCount],
    ['FACILITY_COUNT', facilityCount],
    ['SELECT_COUNT', selectCount],
    ['PAIR_COUNT', demandCount * facilityCount],
    ['MAXIMUM_TOTAL_DEMAND', GPU_CAPACITATED_P_MEDIAN_LIMITS.maximumTotalDemand],
    ['MAXIMUM_UNIT_COST', GPU_CAPACITATED_P_MEDIAN_LIMITS.maximumUnitCost],
    ['MAXIMUM_PRICE', MAXIMUM_PRICE],
    ['MAXIMUM_STEP', MAXIMUM_STEP],
    ['MISSING', GPU_CAPACITATED_P_MEDIAN_MISSING]
  ] as const;

  return entries.map(([name, value]) => `const ${name}: u32 = ${value}u;`).join('\n');
}
