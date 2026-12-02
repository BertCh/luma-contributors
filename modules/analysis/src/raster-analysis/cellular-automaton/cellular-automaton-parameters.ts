// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateCapacity,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';

/** Four bits of each packed transition store a state. */
export const MAXIMUM_CELLULAR_AUTOMATON_STATES = 16;
/** Bounds the graph to at most 128 raster step dispatches per submission. */
export const MAXIMUM_CELLULAR_AUTOMATON_STEPS = 128;

/** Moore uses eight offsets; von Neumann uses four orthogonal offsets. */
export type GPURasterCellularAutomatonNeighborhood = 'moore' | 'von-neumann';
/** Aggregate surrounding cells by counting one state or summing their integer values. */
export type GPURasterCellularAutomatonNeighborAggregation = 'count' | 'sum';
export type GPURasterCellularAutomatonBoundary = 'fixed' | 'wrap' | 'clamp';

/** The transition takes effect with the given probability; otherwise the cell keeps its state. */
export type GPURasterCellularAutomatonTransition = {
  nextState: number;
  /** Defaults to one. Positive probabilities are rounded up to increments of 2^-24. */
  probability?: number;
};

export type GPURasterCellularAutomatonParameterOptions = {
  stateCount: number;
  neighborhood?: GPURasterCellularAutomatonNeighborhood;
  /** Matches the contributor's aggregation. Defaults to 'count'. */
  neighborAggregation?: GPURasterCellularAutomatonNeighborAggregation;
  stepCount: number;
  /** Unsigned 32-bit Philox seed. Defaults to zero. */
  seed?: number;
  /** State counted by the 'count' aggregation. Defaults to one, or zero in a one-state automaton. */
  countedState?: number;
  /** State of out-of-grid samples under the fixed boundary. Defaults to zero. */
  fixedState?: number;
  /** State-major rows with one entry per neighbor aggregate, starting at zero. */
  transitions: readonly (readonly GPURasterCellularAutomatonTransition[])[];
};

export const CELLULAR_AUTOMATON_ID = 'raster-cellular-automaton';
export const CELLULAR_AUTOMATON_UINT32_MAXIMUM = 0xffffffff;
export const CELLULAR_AUTOMATON_PROBABILITY_SCALE = 2 ** 24;
export const CELLULAR_AUTOMATON_PARAMETER_HEADER_LENGTH = 4;

export function validateCellularAutomatonRuleShape(
  id: string,
  stateCount: number,
  neighborhood: GPURasterCellularAutomatonNeighborhood,
  neighborAggregation: GPURasterCellularAutomatonNeighborAggregation
): number {
  validateCapacity(id, 'stateCount', stateCount, 1, MAXIMUM_CELLULAR_AUTOMATON_STATES);
  validateRequirement(
    id,
    neighborhood === 'moore' || neighborhood === 'von-neumann',
    "neighborhood must be 'moore' or 'von-neumann'"
  );
  validateRequirement(
    id,
    neighborAggregation === 'count' || neighborAggregation === 'sum',
    "neighborAggregation must be 'count' or 'sum'"
  );
  const neighborCount = neighborhood === 'moore' ? 8 : 4;
  return 1 + neighborCount * (neighborAggregation === 'sum' ? stateCount - 1 : 1);
}

/**
 * Pack parameters for a caller-owned uint32 GPUParameterBuffer. The graph's stateCount neighborhood and aggregation
 * determine the table shape. Use a stepCount within its maximumSteps.
 */
export function getGPURasterCellularAutomatonParameterValues(
  options: GPURasterCellularAutomatonParameterOptions
): Uint32Array {
  const {
    stateCount,
    neighborhood = 'moore',
    neighborAggregation = 'count',
    stepCount,
    seed = 0,
    transitions
  } = options;
  const {countedState = Math.min(1, stateCount - 1), fixedState = 0} = options;
  const id = CELLULAR_AUTOMATON_ID;
  const transitionColumns = validateCellularAutomatonRuleShape(
    id,
    stateCount,
    neighborhood,
    neighborAggregation
  );
  validateCapacity(id, 'stepCount', stepCount, 0, MAXIMUM_CELLULAR_AUTOMATON_STEPS);
  validateCapacity(id, 'seed', seed, 0, CELLULAR_AUTOMATON_UINT32_MAXIMUM);
  validateCapacity(id, 'countedState', countedState, 0, stateCount - 1);
  validateCapacity(id, 'fixedState', fixedState, 0, stateCount - 1);
  validateRequirement(
    id,
    transitions?.length === stateCount,
    `transitions must contain ${stateCount} state rows`
  );
  const values = new Uint32Array(
    CELLULAR_AUTOMATON_PARAMETER_HEADER_LENGTH + stateCount * transitionColumns
  );
  values.set([stepCount, seed, countedState, fixedState]);
  for (let state = 0; state < stateCount; state++) {
    const row = transitions[state];
    validateRequirement(
      id,
      row?.length === transitionColumns,
      `transitions[${state}] must contain ${transitionColumns} ${neighborAggregation === 'count' ? 'neighbor-count' : 'neighbor-sum'} entries`
    );
    for (let column = 0; column < transitionColumns; column++) {
      const path = `transitions[${state}][${column}]`;
      const transition = row[column];
      validateRequirement(id, Boolean(transition), `${path} must supply a transition`);
      const {nextState, probability = 1} = transition;
      validateCapacity(id, `${path}.nextState`, nextState, 0, stateCount - 1);
      validateRequirement(
        id,
        Number.isFinite(probability) && probability >= 0 && probability <= 1,
        `${path}.probability must be finite in [0, 1]`
      );
      const threshold = Math.ceil(probability * CELLULAR_AUTOMATON_PROBABILITY_SCALE);
      values[CELLULAR_AUTOMATON_PARAMETER_HEADER_LENGTH + state * transitionColumns + column] =
        threshold * MAXIMUM_CELLULAR_AUTOMATON_STATES + nextState;
    }
  }
  return values;
}
