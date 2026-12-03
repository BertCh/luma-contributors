// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Bounds the reference allocation's serial margin and output walks, including empty units. */
export const PERSON_ALLOCATION_MAXIMUM_UNITS = 1024;
/** Bounds the reference allocation's serial walk over occupied slots in each endpoint. */
export const PERSON_ALLOCATION_MAXIMUM_POPULATION = 1024;
/** Four independent words bound rejection sampling; exhaustion invalidates the endpoint draw. */
export const PERSON_ALLOCATION_MAXIMUM_RANDOM_ATTEMPTS = 4;
/** Scenario addresses for the baseline and final endpoints in the shared counter random stream. */
export const PERSON_ALLOCATION_FIRST_SCENARIO = 0x53454700;

/** Seed, then one block per endpoint: population total, unit sizes, group sizes. */
export function getPersonAllocationScratchLength(unitCount: number, groupCount: number): number {
  return 1 + 2 * (1 + unitCount + groupCount);
}
