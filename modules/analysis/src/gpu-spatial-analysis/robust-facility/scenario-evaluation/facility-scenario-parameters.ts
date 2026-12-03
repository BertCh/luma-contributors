// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export const FACILITY_SCENARIO_EVALUATION_ID = 'facility-scenario-evaluation';

/** Duplicate facility rows are detected using one uint32 per invocation. */
export const GPU_FACILITY_SCENARIO_MAXIMUM_FACILITY_COUNT = 32;
/** Bounds the nearest-facility search in each invocation. */
export const GPU_FACILITY_SCENARIO_MAXIMUM_SELECT_COUNT = 8;
/** Gives the segmented reduction at most one term per workgroup lane. */
export const GPU_FACILITY_SCENARIO_MAXIMUM_DEMAND_COUNT = 256;
/** Caps each of the demand term and term status bindings at 4 MiB. */
export const GPU_FACILITY_SCENARIO_MAXIMUM_TERM_COUNT = 2 ** 20;
/** Two operands at this limit yield the selector's maximum valid cost, 2^118. */
export const GPU_FACILITY_SCENARIO_MAXIMUM_INPUT = 2 ** 59;

